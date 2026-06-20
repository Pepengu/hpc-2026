use ocl::{Buffer, ProQue};

fn main() {
    let kernel_src = r#"
        __kernel void hello(__global int* output) {
            int id = get_global_id(0);
            output[id] = id;
        }
    "#;

    let num_items = 4;
    let pro_que = ProQue::builder()
        .src(kernel_src)
        .dims(num_items)
        .build()
        .unwrap();

    let output = Buffer::<i32>::builder()
        .queue(pro_que.queue().clone())
        .len(num_items)
        .build()
        .unwrap();

    let kernel = pro_que
        .kernel_builder("hello")
        .arg(&output)
        .build()
        .unwrap();

    let start = std::time::Instant::now();
    unsafe { kernel.enq().unwrap(); }
    pro_que.queue().finish().unwrap();
    let elapsed = start.elapsed();

    let mut result = vec![0i32; num_items];
    output.read(&mut result).enq().unwrap();

    for id in result {
        println!("Hello from work-item {}", id);
    }
    println!("Time: {:?}", elapsed);
}
