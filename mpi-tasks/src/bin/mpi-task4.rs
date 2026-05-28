use mpi::collective::SystemOperation;
use mpi::traits::*;
use rand::Rng;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();

    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000000".to_string())
        .parse()
        .unwrap();

    let local_n = n / size as usize;

    let start = std::time::Instant::now();

    let mut rng = rand::thread_rng();
    let mut count = 0i32;
    for _ in 0..local_n {
        let x: f64 = rng.gen();
        let y: f64 = rng.gen();
        if x * x + y * y <= 1.0 {
            count += 1;
        }
    }

    let mut total = 0i32;
    world.all_reduce_into(&count, &mut total, SystemOperation::sum());

    let elapsed = start.elapsed();

    if rank == 0 {
        let pi = 4.0 * total as f64 / n as f64;
        println!("Pi = {:.6}, Time: {:?}", pi, elapsed);
    }
}
