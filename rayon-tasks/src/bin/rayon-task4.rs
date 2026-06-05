use rand::Rng;
use rayon::prelude::*;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000000".to_string())
        .parse()
        .unwrap();

    let start = std::time::Instant::now();

    let count: usize = (0..n)
        .into_par_iter()
        .map(|_| {
            let mut rng = rand::thread_rng();
            let x: f64 = rng.gen();
            let y: f64 = rng.gen();
            if x * x + y * y <= 1.0 { 1 } else { 0 }
        })
        .sum();

    let elapsed = start.elapsed();
    let pi = 4.0 * count as f64 / n as f64;

    println!("Pi = {:.6}, Time: {:?}", pi, elapsed);
}
