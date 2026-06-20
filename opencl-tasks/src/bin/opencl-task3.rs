use ocl::{Buffer, ProQue};
use rand::Rng;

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

    let kernel_src = r#"
        __kernel void matvec(__global const float* matrix, __global const float* vector,
                             __global float* result, int n) {
            int row = get_global_id(0);
            int cols = n;

            float sum = 0.0f;
            for (int j = 0; j < cols; j++) {
                sum += matrix[row * cols + j] * vector[j];
            }
            result[row] = sum;
        }
    "#;

    let pro_que = ProQue::builder()
        .src(kernel_src)
        .dims(m)
        .build()
        .unwrap();

    let mut rng = rand::thread_rng();
    let matrix: Vec<f32> = (0..m * n).map(|_| rng.gen()).collect();
    let vector: Vec<f32> = (0..n).map(|_| rng.gen()).collect();

    let matrix_buf = Buffer::<f32>::builder()
        .queue(pro_que.queue().clone())
        .len(m * n)
        .copy_host_slice(&matrix)
        .build()
        .unwrap();

    let vector_buf = Buffer::<f32>::builder()
        .queue(pro_que.queue().clone())
        .len(n)
        .copy_host_slice(&vector)
        .build()
        .unwrap();

    let result_buf = Buffer::<f32>::builder()
        .queue(pro_que.queue().clone())
        .len(m)
        .build()
        .unwrap();

    let kernel = pro_que
        .kernel_builder("matvec")
        .arg(&matrix_buf)
        .arg(&vector_buf)
        .arg(&result_buf)
        .arg(&(n as i32))
        .build()
        .unwrap();

    let start = std::time::Instant::now();
    unsafe { kernel.enq().unwrap(); }
    pro_que.queue().finish().unwrap();
    let elapsed = start.elapsed();

    let mut result = vec![0.0f32; m];
    result_buf.read(&mut result).enq().unwrap();

    println!("Result[0] = {:.6}, Time: {:?}", result[0], elapsed);
}
