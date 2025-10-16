#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]

use embassy_executor::Spawner;
use embassy_time::{Duration, Timer};
use esp_hal::clock::CpuClock;
use esp_hal::Async;
use esp_hal::timer::systimer::SystemTimer;
use esp_hal::timer::timg::TimerGroup;
use esp_hal::uart::{Config as UartConfig, RxConfig, TxConfig, Uart, UartRx, UartTx};
use log::info;
use heapless::Vec;
use serde::Deserialize;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

extern crate alloc;

// Grove Vision AI Module V2 response structures
#[derive(Debug, Deserialize)]
struct GroveResponse {
    #[serde(rename = "type")]
    msg_type: u8,
    name: heapless::String<32>,
    code: i32,
    data: ResponseData,
}

#[derive(Debug, Deserialize)]
struct ResponseData {
    count: u32,
    #[serde(default)]
    perf: heapless::Vec<u32, 3>,
    #[serde(default)]
    boxes: heapless::Vec<heapless::Vec<u32, 6>, 10>,  // Array of arrays: [[x,y,w,h,score,target], ...]
    #[serde(default)]
    resolution: heapless::Vec<u32, 2>,
}

// This creates a default app-descriptor required by the esp-idf bootloader.
// For more information see: <https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/app_image_format.html#application-description>
esp_bootloader_esp_idf::esp_app_desc!();

#[esp_hal_embassy::main]
async fn main(spawner: Spawner) {
    // generator version: 0.4.0

    esp_println::logger::init_logger_from_env();

    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);

    esp_alloc::heap_allocator!(size: 64 * 1024);

    let timer0 = SystemTimer::new(peripherals.SYSTIMER);
    esp_hal_embassy::init(timer0.alarm0);

    info!("Embassy initialized!");

    let rng = esp_hal::rng::Rng::new(peripherals.RNG);
    let timer1 = TimerGroup::new(peripherals.TIMG0);
    let wifi_init = esp_wifi::init(timer1.timer0, rng, peripherals.RADIO_CLK)
        .expect("Failed to initialize WIFI/BLE controller");
    let (mut _wifi_controller, _interfaces) = esp_wifi::wifi::new(&wifi_init, peripherals.WIFI)
        .expect("Failed to initialize WIFI controller");

   
    // Setup UART1 for receiving data from Grove Vision AI Module V2
    // RX: GPIO20, TX: GPIO21 (default UART pins per ESP32-C3 datasheet)
    // Grove Vision AI Module V2 uses 921600 baud by default
    // IMPORTANT: Set FIFO threshold to trigger reads properly in async mode
    let uart_config = UartConfig::default()
        .with_baudrate(921600)
        .with_rx(RxConfig::default()
            .with_fifo_full_threshold(8)  // Lower threshold for small messages
            .with_timeout(10))  // Trigger read after 10 bit times of idle
        .with_tx(TxConfig::default());

    let uart = Uart::new(peripherals.UART1, uart_config)
        .unwrap()
        .with_rx(peripherals.GPIO20)
        .with_tx(peripherals.GPIO21)
        .into_async();

    let (rx, tx) = uart.split();
    // Spawn background tasks
    spawner.spawn(uart_rx_task(rx)).unwrap();
    spawner.spawn(uart_tx_task(tx)).unwrap();
}

#[embassy_executor::task]
async fn uart_tx_task(mut tx: UartTx<'static, Async>) {
    use embedded_io_async::Write;

    info!("UART TX task started");
    // Wait a bit for the Grove module to initialize
    Timer::after(Duration::from_millis(2000)).await;

    // First try a simple AT command to test connectivity
    let _ = tx.write_all(b"AT\r");
    let _ = tx.flush();
    Timer::after(Duration::from_millis(500)).await;

    loop {
        // Send AT+INVOKE command to trigger inference once
        // Use -1 for continuous inference, or 1 for single shot
        let _ = tx.write_all(b"AT+INVOKE=1,0,0\r").await;
        let _ = tx.flush();

        // Wait for response and next inference cycle
        Timer::after(Duration::from_millis(2000)).await;
    }
}

#[embassy_executor::task]
async fn uart_rx_task(mut rx: UartRx<'static, Async>) {
    let mut buffer = [0u8; 64];
    let mut json_buffer: Vec<u8, 8192> = Vec::new();  // Accumulate JSON here
    let mut brace_depth = 0;

    info!("UART RX task started");

    loop {
        match embedded_io_async::Read::read(&mut rx, &mut buffer).await {
            Ok(len) if len > 0 => {
                for &byte in &buffer[..len] {
                    // Track when we're inside a JSON object
                    if byte == b'{' {
                        if brace_depth == 0 {
                            json_buffer.clear();
                        }
                        brace_depth += 1;
                    }

                    // Accumulate JSON bytes when inside an object
                    if brace_depth > 0 {
                        if json_buffer.push(byte).is_err() {
                            info!("JSON buffer overflow, resetting");
                            json_buffer.clear();
                            brace_depth = 0;
                            continue;
                        }
                    }

                    // Detect end of JSON message
                    if byte == b'}' {
                        brace_depth -= 1;
                        if brace_depth == 0 {

                            // Try to parse the complete JSON
                            if let Ok(json_str) = core::str::from_utf8(&json_buffer) {
                                // Only parse type 1 INVOKE messages (detection results)
                                // Check that "type": 1 appears at the start of the JSON (before "name")
                                if json_str.starts_with("{\"type\": 1,") || json_str.starts_with("{\"type\":1,") {

                                    match serde_json_core::from_str::<GroveResponse>(json_str) {
                                        Ok((response, _)) => {
                                            info!("=== Detection Result ===");
                                            info!("Message: {}", response.name.as_str());
                                            info!("Object count: {}", response.data.count);
                                            info!("Performance (ms): {:?}", response.data.perf.as_slice());
                                            info!("Resolution: {}x{}",
                                                response.data.resolution.get(0).unwrap_or(&0),
                                                response.data.resolution.get(1).unwrap_or(&0));

                                            for (i, bbox) in response.data.boxes.iter().enumerate() {
                                                if bbox.len() >= 6 {
                                                    info!("Object {}: x={}, y={}, w={}, h={}, score={}, target={}",
                                                        i, bbox[0], bbox[1], bbox[2], bbox[3], bbox[4], bbox[5]);
                                                }
                                            }
                                            info!("=====================");
                                        }
                                        Err(e) => {
                                            info!("Parse error: {:?}", e);
                                            info!("Full JSON: {}", json_str);
                                        }
                                    }
                                }
                                // Silently ignore all other message types
                            }
                            json_buffer.clear();
                        }
                    }
                }
            }
            Ok(_) => {
                Timer::after(Duration::from_millis(10)).await;
            }
            Err(_) => {
                info!("UART read error");
                Timer::after(Duration::from_millis(100)).await;
            }
        }
    }
}
