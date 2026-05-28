use mpi::traits::*;
use rand::Rng;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    let root_rank = 0;
    let root_process = world.process_at_rank(root_rank);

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

    let rows_per_proc = m / size as usize;

    let mut matrix = vec![0.0f64; m * n];
    let mut vector = vec![0.0f64; n];

    if rank == root_rank {
        let mut rng = rand::thread_rng();
        for x in matrix.iter_mut() {
            *x = rng.gen();
        }
        for x in vector.iter_mut() {
            *x = rng.gen();
        }
    }

    let mut local_rows = vec![0.0f64; rows_per_proc * n];

    let start = std::time::Instant::now();

    if rank == root_rank {
        root_process.scatter_into_root(&matrix, &mut local_rows[..]);
    } else {
        root_process.scatter_into(&mut local_rows[..]);
    }

    root_process.broadcast_into(&mut vector[..]);

    let mut local_result = vec![0.0f64; rows_per_proc];
    for i in 0..rows_per_proc {
        let mut sum = 0.0;
        for j in 0..n {
            sum += local_rows[i * n + j] * vector[j];
        }
        local_result[i] = sum;
    }

    let mut result = vec![0.0f64; m];
    if rank == root_rank {
        root_process.gather_into_root(&local_result[..], &mut result[..]);
    } else {
        root_process.gather_into(&local_result[..]);
    }

    let elapsed = start.elapsed();

    if rank == root_rank {
        println!("Result[0] = {:.6}, Time: {:?}", result[0], elapsed);
    }
}
