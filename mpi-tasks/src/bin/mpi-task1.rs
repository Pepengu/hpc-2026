use mpi::traits::*;

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    let rank = world.rank();
    let size = world.size();

    let start = std::time::Instant::now();
    println!("Hello from process {}/{}", rank, size);
    let elapsed = start.elapsed();

    if rank == 0 {
        println!("Time: {:?}", elapsed);
    }
}
