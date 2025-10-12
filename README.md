# DPCN
This is the code for implementing the DPCN algorithm :`DPCN: Enabling Efficient Multi-Agent Path Finding via Decentralized-Planning-Centralized-Negotiation Paradigm`

## Requirements

Python == 3.8
    
## Running Code

* Modify the parameters in `alg_parameters.py` to set the desired training setting and recording methods.
* Call python `driver.py`.
    
## Key Files

`alg_parameters.py` - Training parameters.

`driver.py` - Driver of program. 

`episodic_buffer.py` - Defines the episodic buffer used to generate intrinsic rewards.

`eval_model.py` - Evaluates trained model in random maps.

`mapf_gym.py` - Defines the classical Reinforcement Learning environment of Multi-Agent Pathfinding.

`model.py` - Defines the neural network-based operation model of INN. 

`net.py` - Defines network architecture of INN.

`pointer_model.py` - Defines the neural network-based operation model of PNSE. 

`pointer-net.py` - Defines network architecture of PNSE.

`runner.py` - A single process for collecting training data. 


## Trained model

Fully trained PNSE model - `trained-model/net_checkpoint.pkl`
