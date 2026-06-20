use ocl::{Buffer, ProQue};
use rand::Rng;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "1000".to_string())
        .parse()
        .unwrap();

    let kernel_src = r#"
        __kernel void max_reduce(__global const int* data, __global int* partial_max, int n) {
            int gid = get_global_id(0);
            int num_items = get_global_size(0);
            int chunk = (n + num_items - 1) / num_items;
            int start = gid * chunk;
            int end = min(start + chunk, n);

            int local_max = data[start];
            for (int i = start + 1; i < end; i++) {
                if (data[i] > local_max) {
                    local_max = data[i];
                }
            }
            partial_max[gid] = local_max;
        }

        __kernel void count_max(__global const int* data, __global int* partial_count,
                                int n, int global_max) {
            int gid = get_global_id(0);
            int num_items = get_global_size(0);
            int chunk = (n + num_items - 1) / num_items;
            int start = gid * chunk;
            int end = min(start + chunk, n);

            int cnt = 0;
            for (int i = start; i < end; i++) {
                if (data[i] == global_max) {
                    cnt++;
                }
            }
            partial_count[gid] = cnt;
        }
    "#;

    let num_work_items = 64;
    let pro_que = ProQue::builder()
        .src(kernel_src)
        .dims(num_work_items)
        .build()
        .unwrap();

    let mut rng = rand::thread_rng();
    let data: Vec<i32> = (0..n).map(|_| rng.gen_range(0..1000)).collect();

    let data_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(n)
        .copy_host_slice(&data)
        .build()
        .unwrap();

    let partial_max_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(num_work_items)
        .build()
        .unwrap();

    let kernel_max = pro_que
        .kernel_builder("max_reduce")
        .arg(&data_buf)
        .arg(&partial_max_buf)
        .arg(&(n as i32))
        .build()
        .unwrap();

    let start = std::time::Instant::now();

    unsafe { kernel_max.enq().unwrap(); }
    pro_que.queue().finish().unwrap();

    let mut partial_max = vec![0i32; num_work_items];
    partial_max_buf.read(&mut partial_max).enq().unwrap();

    let global_max = *partial_max.iter().max().unwrap();

    let partial_count_buf = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(num_work_items)
        .build()
        .unwrap();

    let kernel_count = pro_que
        .kernel_builder("count_max")
        .arg(&data_buf)
        .arg(&partial_count_buf)
        .arg(&(n as i32))
        .arg(&global_max)
        .build()
        .unwrap();

    unsafe { kernel_count.enq().unwrap(); }
    pro_que.queue().finish().unwrap();

    let mut partial_count = vec![0i32; num_work_items];
    partial_count_buf.read(&mut partial_count).enq().unwrap();

    let elapsed = start.elapsed();

    let total_count: i32 = partial_count.iter().sum();
    println!("Max: {}, Count: {}, Time: {:?}", global_max, total_count, elapsed);
}
