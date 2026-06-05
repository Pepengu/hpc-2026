use rand::Rng;
use rayon::prelude::*;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000".to_string())
        .parse()
        .unwrap();

    let mut rng = rand::thread_rng();
    let data: Vec<i32> = (0..n).map(|_| rng.gen_range(0..100)).collect();

    let start = std::time::Instant::now();
    let sum: i32 = data.par_iter().sum();
    let elapsed = start.elapsed();

    println!("Sum: {}, Time: {:?}", sum, elapsed);
}
