use ocl::{Buffer, ProQue};
use rand::Rng;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000".to_string())
        .parse()
        .unwrap();

    let kernel_src = r#"
        __kernel void sum(__global const int* data, __global int* partial, int n) {
            int gid = get_global_id(0);
            int num_items = get_global_size(0);
            int chunk = (n + num_items - 1) / num_items;
            int start = gid * chunk;
            int end = min(start + chunk, n);

            int s = 0;
            for (int i = start; i < end; i++) {
                s += data[i];
            }
            partial[gid] = s;
        }
    "#;

    let num_work_items = 64;
    let pro_que = ProQue::builder()
        .src(kernel_src)
        .dims(num_work_items)
        .build()
        .unwrap();

    let mut rng = rand::thread_rng();
    let data: Vec<i32> = (0..n).map(|_| rng.gen_range(0..100)).collect();

    let data_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(n)
        .copy_host_slice(&data)
        .build()
        .unwrap();

    let partial_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(num_work_items)
        .build()
        .unwrap();

    let kernel = pro_que
        .kernel_builder("sum")
        .arg(&data_buf)
        .arg(&partial_buf)
        .arg(&(n as i32))
        .build()
        .unwrap();

    let start = std::time::Instant::now();
    unsafe { kernel.enq().unwrap(); }
    pro_que.queue().finish().unwrap();
    let elapsed = start.elapsed();

    let mut partial = vec![0i32; num_work_items];
    partial_buf.read(&mut partial).enq().unwrap();

    let total: i32 = partial.iter().sum();
    println!("Sum: {}, Time: {:?}", total, elapsed);
}
