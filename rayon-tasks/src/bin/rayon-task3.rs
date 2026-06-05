use rand::Rng;
use rayon::prelude::*;

fn main() {
    let m: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "100".to_string())
        .parse()
        .unwrap();
    let n: usize = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "100".to_string())
        .parse()
        .unwrap();

    let mut rng = rand::thread_rng();
    let matrix: Vec<f64> = (0..m * n).map(|_| rng.gen()).collect();
    let vector: Vec<f64> = (0..n).map(|_| rng.gen()).collect();

    let start = std::time::Instant::now();

    let result: Vec<f64> = (0..m)
        .into_par_iter()
        .map(|i| {
            let row_start = i * n;
            let mut sum = 0.0;
            for j in 0..n {
                sum += matrix[row_start + j] * vector[j];
            }
            sum
        })
        .collect();

    let elapsed = start.elapsed();

    println!("Result[0] = {:.6}, Time: {:?}", result[0], elapsed);
}
