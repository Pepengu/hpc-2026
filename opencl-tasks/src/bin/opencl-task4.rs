use ocl::{Buffer, ProQue};
use rand::Rng;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000000".to_string())
        .parse()
        .unwrap();

    let kernel_src = r#"
        uint xorshift(uint state) {
            state ^= state << 13u;
            state ^= state >> 17u;
            state ^= state << 5u;
            return state;
        }

        __kernel void pi(__global int* hits, int total_points, uint base_seed) {
            int gid = get_global_id(0);
            int num_items = get_global_size(0);
            int chunk = (total_points + num_items - 1) / num_items;
            int start = gid * chunk;
            int end = min(start + chunk, total_points);

            uint state = base_seed + gid * 1234567u;
            int local_hits = 0;

            for (int i = start; i < end; i++) {
                state = xorshift(state);
                uint x_val = state % 10000u;
                state = xorshift(state);
                uint y_val = state % 10000u;

                float x = (float)x_val / 10000.0f;
                float y = (float)y_val / 10000.0f;

                if (x * x + y * y <= 1.0f) {
                    local_hits++;
                }
            }
            hits[gid] = local_hits;
        }
    "#;

    let num_work_items = 64;
    let pro_que = ProQue::builder()
        .src(kernel_src)
        .dims(num_work_items)
        .build()
        .unwrap();

    let mut host_rng = rand::thread_rng();
    let base_seed: u32 = host_rng.gen();

    let hits_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(num_work_items)
        .build()
        .unwrap();

    let kernel = pro_que
        .kernel_builder("pi")
        .arg(&hits_buf)
        .arg(&(n as i32))
        .arg(&(base_seed as u32))
        .build()
        .unwrap();

    let start = std::time::Instant::now();
    unsafe { kernel.enq().unwrap(); }
    pro_que.queue().finish().unwrap();
    let elapsed = start.elapsed();

    let mut hits = vec![0i32; num_work_items];
    hits_buf.read(&mut hits).enq().unwrap();

    let total_hits: i32 = hits.iter().sum();
    let pi = 4.0 * total_hits as f64 / n as f64;

    println!("Pi = {:.6}, Time: {:?}", pi, elapsed);
}
