import numpy as np
import talamo
import torch
import torchvision

from talamo.topologyzoo import Feedforward2Layer
from talamo.snn.containers import Snn
from talamo.pipeline.elements import Pipeline, PreprocessingStep
from talamo.utils import ParameterType
from talamo.utils.data import Dataset, DenseDataset

####################### Fix the random seed #######################
# This is used to reproduce the same result for each run

seed = 0
np.random.seed(seed)
torch.manual_seed(seed)

####################### Prepare the dataset #######################
# Create dataset from the downloaded MNIST data

# Load the datasets
train_data = torchvision.datasets.MNIST(root="dataset", train=True, download=True)
train_labels = train_data.targets.numpy()
train_dataset = DenseDataset(np.array(train_data.data, dtype=float), labels=train_labels)

test_data = torchvision.datasets.MNIST(root="dataset", train=False, download=True)
test_labels = test_data.targets.numpy()
test_dataset = DenseDataset(np.array(test_data.data, dtype=float), labels=test_labels)

####################### Subsample the MNIST dataset #######################
# The original size of the MNIST dataset doesn't fit the hardware capacity, so
# we need to define a class to subsample the images

# Define the subsampling as a preprocessing step
class Subsample(PreprocessingStep):

    def __call__(self, input_data: Dataset) -> DenseDataset:
        x = input_data.data_as_numpy()

        # Cutout border of images
        x = x[:, 2:-2, 2:-2]
        x = x.reshape(x.shape[0], -1)

        # Subsampling of MNIST
        idx = np.arange(0, x.shape[1], 5)
        x = x[:, idx]

        return DenseDataset(x, input_data.ids(), input_data.labels())

####################### Define the encoder #########################
# define the encoder and encode the subsampled MNIST image data to a sequence
# of spikes

# Define encoder
encoder = talamo.encoders.c1.PeriodicRateEncoder(f_min=0, f_max=2e05, data_min=0, data_max=255, t_max=100e-06)

####################### Define the network #######################
# define the network topology and model parameters

# Define the model
gradient_func = talamo.snn.gradient.fast_sigmoid_surrogate_gradient_descent()
neuron_model = talamo.snn.neuron.c1.digital_neuron(spike_gradient=gradient_func)
synapse_model = talamo.snn.synapse.c1.digital_synapse()
model = Feedforward2Layer(input_size=116, output_size=10, neuron=neuron_model, synapse=synapse_model, autoresolve=True)

####################### Define the spike decoder #######################
# create the decoder to decode the spike output from the network
decoder = talamo.decoders.MaxRateDecoder()

####################### Define the pipeline #######################
# concatenate all steps to create an application pipeline
snn_step = Snn(model)
pipe = Pipeline([Subsample(), encoder, snn_step, decoder])
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
pipe.to(device)

####################### Train the pipeline #######################

# get all the parameters in the pipeline, in this case, only the SNN model
# has parameter, so it is also possible to use `torch_params = model.parameters()`
torch_params = pipe.query_torch_params("*", ParameterType.PARAMETER, False)
weight_quantizer = talamo.quantization.RoundAndClamp(all_params=torch_params,
                                                     lower_limit=-128, upper_limit=127, add_remainder=True)
optimizer = torch.optim.Adamax(params=torch_params, lr=0.6, betas=(0.9, 0.999))
loss_fn = torch.nn.NLLLoss()
pipe.fit(
    dataset=train_dataset,
    dataloader_args={"batch_size": 64, "shuffle": True},
    epochs=1,
    optimizer=optimizer,
    loss_function=loss_fn)

####################### Evaluate the performance #######################

# Evaluate the pipeline in pytorch
print("evaluate in pytorch")
pipe.evaluate(test_dataset)

# Apply post-training quantization
pipe.quantize(quantizers=[weight_quantizer])

# Evaluate the pipeline in hardware
print("evaluate in hardware")
# create the hardware device object
soc = talamo.device.c1.Soc()
# move the SNN step to hardware for execution
snn_step.to(soc)
hw_eval_rec = pipe.evaluate(dataset=test_dataset)
