
#include "lib/task.h"
#include "kernel_data_normalization.h"
#include "kernel_data_normalization_internal.h"


typedef struct {
    data_normalization_kernel_param_t *params;
    const float *input;
    float *output;
} data_normalization_work_arg_t;
data_normalization_work_arg_t data_normalization_work_arg;

TASK_DECLARE(data_normalization_work);
TASK_DEFINE_STATE(data_normalization_work, data_normalization_work);
TASK_DEFINE(data_normalization_work)
{
    data_normalization_work_arg_t *arg = (data_normalization_work_arg_t *)task_arg;

    // Normalize the input data using min-max normalization
    for(int i = 0; i < arg->params->input_size; i++) {
        arg->output[i] = (arg->input[i] - arg->params->min_val) / (arg->params->max_val - arg->params->min_val);
    }

    // and finally let the pipeline know that we are done
    KERNEL_DONE();
}
TASK_ENDDEF


/**
 * @brief This function will be called by the pipeline to perform the core work of the data normalization kernel.
 * It is the only function for the custom kernel that the user needs to implement.
 *
 * After the kernel is done executing, `KERNEL_DONE()` must be called. This will notify the pipeline that
 * it can continue processing the data by sending the output as input to the next kernel.
 *
 * This core work function will not be called more than once concurrently. Only after `KERNEL_DONE()` is called,
 * it can be called with new input data. Thus, it's safe to store data in static variables.
 *
 * @param hdl Handle to the kernel parameters
 * @param in A pointer to the input data
 * @param out A pointer to the output data
 *
 */
void data_normalization_core_work_impl(kernel_handle_t hdl,
        const float *in,
        float *out,
        bool dummy) {

    /* The `data_normalization_kernel_param_t` definition can be found in `kernel_data_normalization.h`, that is
       automatically generated in the application folder, under `kernels_c/include`. The parameters are set in the
       Python code as `EmbeddedKernelParams` in `EmbeddedKernelInfo`. */
    data_normalization_work_arg.params = (data_normalization_kernel_param_t*) hdl;
    data_normalization_work_arg.input = in;
    data_normalization_work_arg.output = out;
    task_set_arg(data_normalization_work, (uint32_t)&data_normalization_work_arg);

    /* We start a task that processes the data to prevent blocking the full pipeline */
    task_start_data_normalization_work(data_normalization_work);
}
