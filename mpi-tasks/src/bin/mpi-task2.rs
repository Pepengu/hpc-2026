use mpi::collective::SystemOperation;
use mpi::traits::*;
use rand::Rng;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();
    let root_rank = 0;
    let root_process = world.process_at_rank(root_rank);

    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000".to_string())
        .parse()
        .unwrap();

    let mut data = vec![0i32; n];
    if rank == root_rank {
        let mut rng = rand::thread_rng();
        for x in data.iter_mut() {
            *x = rng.gen_range(0..100);
        }
    }

    let chunk_size = n / size as usize;
    let mut local = vec![0i32; chunk_size];

    let start = std::time::Instant::now();

    if rank == root_rank {
        root_process.scatter_into_root(&data, &mut local[..]);
    } else {
        root_process.scatter_into(&mut local[..]);
    }

    let local_sum: i32 = local.iter().sum();
    let mut global_sum = 0i32;

    world.all_reduce_into(&local_sum, &mut global_sum, SystemOperation::sum());

    let elapsed = start.elapsed();

    if rank == root_rank {
        println!("Sum: {}, Time: {:?}", global_sum, elapsed);
    }
}
