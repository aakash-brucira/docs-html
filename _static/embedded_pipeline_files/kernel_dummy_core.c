#include "lib/task.h"
#include "utils/console_io.h"
#include "kernel_dummy.h"
#include "kernel_dummy_internal.h"
#include <math.h>

typedef struct {
    dummy_kernel_param_t *params;
    const float *input;
    uint32_t *output;
} dummy_work_arg_t;
dummy_work_arg_t dummy_work_arg;

TASK_DECLARE(dummy_work);
TASK_DEFINE_STATE(dummy_work, dummy_work);
TASK_DEFINE(dummy_work)
{
    dummy_work_arg_t *args = (dummy_work_arg_t *)task_arg;
    uint32_t *out = args->output;

    float accel_x = args->input[0];
    float accel_y = args->input[1];
    float accel_z = args->input[2];

    if (accel_x < 0) {
        *out = 0;
    } else {
        *out = 1;
    }

    KERNEL_DONE();
}

TASK_ENDDEF
void dummy_core_work_impl(kernel_handle_t hdl,
        const float *in,
        uint32_t *out,
        bool dummy) {
    dummy_work_arg.params = (dummy_kernel_param_t*) hdl;
    dummy_work_arg.input = in;
    dummy_work_arg.output = out;
    task_set_arg(dummy_work, (uint32_t)&dummy_work_arg);

    task_start_dummy_work(dummy_work);
}

