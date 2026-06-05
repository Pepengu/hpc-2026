use std::sync::Mutex;

fn main() {
    let num_threads = 4;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .unwrap();

    let start = std::time::Instant::now();

    let output = Mutex::new(());
    pool.scope(|s| {
        for i in 0..num_threads {
            let _lock = &output;
            s.spawn(move |_| {
                let _guard = _lock.lock().unwrap();
                println!("Hello from thread {}", i);
            });
        }
    });

    let elapsed = start.elapsed();
    println!("Time: {:?}", elapsed);
}
