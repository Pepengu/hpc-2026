use rand::Rng;
use rayon::prelude::*;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000".to_string())
        .parse()
        .unwrap();

    let mut rng = rand::thread_rng();
    let data: Vec<i32> = (0..n).map(|_| rng.gen_range(0..1000)).collect();

    let start = std::time::Instant::now();

    let max = data.par_iter().max().unwrap();
    let count = data.par_iter().filter(|&&x| x == *max).count();

    let elapsed = start.elapsed();

    println!("Max: {}, Count: {}, Time: {:?}", max, count, elapsed);
}
