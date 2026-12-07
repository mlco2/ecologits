# Environmental Impacts of LLM Inference

## Introduction

The environmental impacts of a request, \\(I\_{\\text{request}}\\) to a Large Language Model (LLM) can be divided into two components: the usage impacts, \\(I\_{\\text{request}}^{\\text{u}}\\), which account for energy consumption, and the embodied impacts, \\(I\_{\\text{request}}^{\\text{e}}\\), which account for resource extraction, hardware manufacturing, and transportation:

\\\[ \\begin{equation\*} \\begin{split} I\_{\\text{request}}&=I\_{\\text{request}}^{\\text{u}} + I\_{\\text{request}}^{\\text{e}} \\\\ &= E\_{\\text{request}} \\times F\_{\\text{em}}+\\frac{\\Delta T}{\\Delta L} \\times I\_{\\text{server}}^{\\text{e}}, \\end{split} \\end{equation\*} \\\]

where \\(E\_{\\text{request}}\\) represents the energy consumption of the IT resources associated with the request. \\(F\_{\\text{em}}\\) denotes the impact factor of electricity consumption, which varies depending on the location and time. Furthermore, \\(I\_{\\text{server}}^{\\text{e}}\\) captures the embodied impacts of the IT resources, and \\(\\frac{\\Delta T}{\\Delta L}\\) signifies the hardware utilization factor, calculated as the computation time divided by the lifetime of the hardware.

## Usage impacts

To assess the usage impacts of an LLM inference, we first need to estimate the energy consumption of the server, which is equipped with one or more GPUs. We will also take into account the energy consumption of cooling equipment integrated with the data center, using the Power Usage Effectiveness (PUE) metric.

Subsequently, we can calculate the environmental impacts by using the \\(F\_{\\text{em}}\\) impact factor of the electricity mix. Ideally, \\(F\_{\\text{em}}\\) should vary with location and time to accurately reflect the local energy mix.

### Modeling GPU energy consumption

By leveraging the open dataset from the [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>), we can estimate the energy consumption of the GPU using a parametric model. This leaderboard aims at being as close as possible to production conditions (vLLM on NVIDIA H100 GPUs, see [the paper](<https://arxiv.org/pdf/2505.06371>) for more information).

> [!NOTE]
>
> **On the ML.ENERGY dataset filtering**
>
> In order to have relevant data and avoid outliers, we have filtered the dataset to keep only (1) the benchmark on NVIDIA H100 80GB HBM3 GPUs, (2) batch sizes no larger than 512 and (3) models no larger than 200B parameters.

We approximate energy consumption per output token as a function of the number of activate parameters, denoted as \\(P\_{\\text{active}}\\), and the batch size, denoted as \\(B\\).

> [!NOTE]
>
> **What are active parameters?**
>
> We distinguish between active parameters and total parameter count for Sparse Mixture-of-Experts (SMoE) models. The total parameter count is used to determine the number of required GPUs to load the model into memory. In contrast, the active parameter count is used to estimate the energy consumption of a single GPU. In practice, SMoE models exhibit lower energy consumption per GPU compared to dense models of equivalent size (in terms of total parameters).
>
> - For a dense model: \\(P\_{\\text{active}} = P\_{\\text{total}}\\)
> - For a SMoE model: \\(P\_{\\text{active}} = P\_{\\text{total}} / \\text{number of active experts}\\)

> [!NOTE]
>
> **What is the batch size?**
>
> The batch size \\(B\\) is the number of requests that the server can handle concurrently. A large batch size decreases the energy used for a unique request, but increases the latency. The providers aim at finding a good tradeoff between energy efficiency and latency.

To be consistent with observed behaviors while staying relatively simple we opted to fit a function of the form

\\\[ f\_E(P\_{\\text{active}}, B) = \\alpha e^{\\beta B} P\_{\\text{active}} + \\gamma \\\]

that is **linear** with \\(P\_{\\text{active}}\\) and **exponential** with \\(B\\). We fitted such a model with the data, and got

- \\(\\alpha = 1.17 \\times 10^{-6}\\),
- \\(\\beta = -1.12 \\times 10^{-2}\\),
- \\(\\gamma = 4.05 \\times 10^{-5}\\),

The result is illustrated below.

[![Figure: Energy consumption per output token vs. number of active parameters ](<https://ecologits.ai/latest/assets/methodology/llm/figure_energy.png>)](<https://ecologits.ai/latest/assets/methodology/llm/figure_energy.png>)

Figure: Energy consumption (in Wh) per output token vs. number of active parameters (in billions). The points are the datapoints from the [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>), and the lines are the result of our regression for fixed batch sizes (64, 128, 256).

> [!WARNING]
>
> **From now on, we consider that the batch size is fixed to \\(B = 64\\).**

Using these values, we can estimate the energy consumption of a simple GPU for the entire request, given the number of output tokens \\(\\\#T\_{\\text{out}}\\) and the number of active parameters \\(P\_{\\text{active}}\\):

\\\[ E\_{\\text{GPU}}(\\\#T\_{\\text{out}}, P\_{\\text{active}}) = \\\#T\_{\\text{out}} \\times f\_E(P\_{\\text{active}}, 64), \\\]

where \\(f\_E\\) is the linear-exponential model cited above.

If the model requires multiple GPUs to be loaded into VRAM, the energy consumption \\(E\_{\\text{GPU}}\\) should be multiplied by the number of required GPUs, \\(\\text{GPU}\\) (see [below](<#complete-server-energy-consumption>)).

### Modeling server energy consumption

To estimate the energy consumption of the entire server, we will use the previously estimated GPU energy model and separately estimate the energy consumption of the server itself (without GPUs), denoted as \\(E\_{\\text{server} \\backslash \\text{GPU}}\\).

#### Server energy consumption without GPUs

To model the energy consumption of the server without GPUs, we consider a fixed power consumption, \\(W\_{\\text{server} \\backslash \\text{GPU}}\\), during inference (or generation latency), denoted as \\(\\Delta T\\). We assume that the server hosts multiple GPUs, but not all of them are actively used for the target inference. Therefore, we account for a portion of the energy consumption based on the number of required GPUs, \\(\\text{GPU}\\). Finally, we divide by the batch size \\(B\\) to account the server energy for a single request:

\\\[ E\_{\\text{server} \\backslash \\text{GPU}}(\\Delta T) = \\Delta T \\times W\_{\\text{server} \\backslash \\text{GPU}} \\times \\frac{\\text{GPU}}{\\\#\\text{GPU}\_{\\text{installed}}} \\times \\frac{1}{B}. \\\]

For a typical high-end GPU-accelerated cloud instance, we use \\(W\_{\\text{server} \\backslash \\text{GPU}} = 1.2\\) kW and \\(\\\#\\text{GPU}\_{\\text{installed}} = 8\\).

> [!NOTE]
>
> **Server configuration and average power**
>
> We use as a reference the `p5.48xlarge` AWS cloud instance. With [BoaviztAPI](<https://github.com/Boavizta/boaviztapi>), we can estimate the average power of such instance with the following request:
>
> ```shell
> curl -X 'POST' \
>     'https://api.boavizta.org/v1/cloud/instance?verbose=true' \
>     -H 'accept: application/json' \
>     -H 'Content-Type: application/json' \
>     -d '{
>         "provider": "aws",
>         "instance_type": "p5.48xlarge"
>     }' | jq .verbose.avg_power
> ```

#### Estimating the generation latency

The generation latency, \\(\\Delta T\\), is the duration of the inference measure on the server and is independent of networking latency. It is estimated based on real-world statistical metrics from [OpenRouter](<https://openrouter.ai>) when available and falls back to an alternative approach using the [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>) benchmark, previously mentioned.

It is decomposed into two phases: the **pre-fill latency** (or time-to-first-token) denoted as \\(\\text{TTFT}\\) and the **decode latency** (related to the throughput or tokens-per-second), denoted as \\(\\text{TPS}\\), both of which can be collected for many different providers and models thanks to [OpenRouter](<https://openrouter.ai>).

Using these values, we can estimate the generation latency for the entire request given the number of output tokens, \\(\\\#T\_{\\text{out}}\\). When possible, we also measure the request latency, \\(\\Delta T\_{\\text{request}}\\), and use it as the maximum bound for the generation latency:

\\\[ \\Delta T(\\\#T\_{\\text{out}}) = \\min \\left\\{ \\text{TTFT} + \\frac{\\\#T\_{\\text{out}}}{\\text{TPS}}, \\Delta T\_{\\text{request}}\\right\\}. \\\]

> [!NOTE]
>
> **Alternative approach using ML.ENERGY benchmark data (will be deprecated)**
>
> When OpenRouter data is not available for a specific model or provider we fall back on the method using benchmarking data (same as energy consumption for GPUs).
>
> To be consistent with observed behaviors while staying relatively simple we opted to fit a function of the form
>
> \\\[ f\_L(P\_{\\text{active}}, B) = \\alpha P\_{\\text{active}} + \\beta B + \\gamma, \\\]
>
> that is linear in both the number of parameters and the batch size.
>
> We find the values :
>
> - \\(\\alpha = 6.78 \\times 10^{-4}\\),
> - \\(\\beta = 3.12 \\times 10^{-4}\\),
> - \\(\\gamma = 1.94 \\times 10^{-2}\\),
>
> The result is illustrated below.
>
> [![Figure: Latency per output token vs. number of active parameters ](<https://ecologits.ai/latest/assets/methodology/llm/figure_latency.png>)](<https://ecologits.ai/latest/assets/methodology/llm/figure_latency.png>)
>
> Figure: Latency (in s) per output token vs. number of active parameters (in billions). The points are the datapoints from the [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>), and the lines are the result of our regression for fixed batch sizes (64, 128, 256)
>
> Using these values, we can estimate the generation latency for the entire request given the number of output tokens, \\(\\\#T\_{\\text{out}}\\), and the number of active parameters, \\(P\_{\\text{active}}\\). When possible, we also measure the request latency, \\(\\Delta T\_{\\text{request}}\\), and use it as the maximum bound for the generation latency:
>
> \\\[ \\Delta T(\\\#T\_{\\text{out}}, P\_{\\text{active}}, \\Delta T\_{\\text{request}}) = \\min \\left\\{ \\\#T\_{\\text{out}} \\times f\_L(P\_{\\text{active}}, 64), \\Delta T\_{\\text{request}} \\right\\}. \\\]

#### Estimating the number of active GPUs

To estimate the number of required GPUs, \\(\\text{GPU}\\), to load the model in virtual memory, we divide the required memory to host the LLM for inference, noted \\(M\_{\\text{model}}\\), by the memory available on one GPU, noted \\(M\_{\\text{GPU}}\\).

The required memory to host the LLM for inference is estimated based on the total number of parameters and the number of bits used for model weights related to quantization. We also apply a memory overhead of \\(1.2\\) (see ):

\\\[ M\_{\\text{model}}(P\_{\\text{total}},Q)=1.2 \\times \\frac{P\_{\\text{total}} \\times Q}{8}. \\\]

The minimum number of GPUs needed to hold the model is:

\\\[ n(P\_{\\text{total}},Q,M\_{\\text{GPU}}) = \\left\\lceil \\frac{M\_{\\text{model}}(P\_{\\text{total}},Q)}{M\_{\\text{GPU}}} \\right\\rceil. \\\]

We then round this value up to obtain the number of required GPUs. If the model fits in a single server, we round up to the next power of two, without exceeding the number of GPUs installed in the server. Otherwise, we round up to a whole number of servers:

\\\[ \\text{GPU}(P\_{\\text{total}},Q,M\_{\\text{GPU}}) = \\begin{cases} \\min \\left\\{ 2^{\\left\\lceil \\log\_2 n \\right\\rceil}, \\\#\\text{GPU}\_{\\text{installed}} \\right\\} & \\text{if } n \\leq \\\#\\text{GPU}\_{\\text{installed}}, \\\\ \\\#\\text{GPU}\_{\\text{installed}} \\times \\left\\lceil \\dfrac{n}{\\\#\\text{GPU}\_{\\text{installed}}} \\right\\rceil & \\text{otherwise.} \\end{cases} \\\]

To stay consistent with previous assumptions based on [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>) data, we use \\(M\_{\\text{GPU}} = 80\\) GB for an NVIDIA H100 80GB GPU, \\(Q = 16\\) bits and \\(\\\#\\text{GPU}\_{\\text{installed}} = 8\\). Within a server, we round up in base 2 to make sure we have a coherent number of GPUs being deployed: 1, 2, 4 or 8. Larger models are deployed across several servers, which does not require a power-of-two number of servers, so we allocate full servers: 16, 24, 32, 40...

#### Complete server energy consumption

The total server energy consumption for the request, \\(E\_{\\text{server}}\\), is computed as follows:

\\\[ E\_{\\text{server}} = E\_{\\text{server} \\backslash \\text{GPU}} + \\text{GPU} \\times E\_{\\text{GPU}}. \\\]

### Modeling request energy consumption

To estimate the energy consumption of the request, we multiply the previously computed server energy by the Power Usage Effectiveness (PUE) to account for cooling equipment in the data center:

\\\[ E\_{\\text{request}} = \\text{PUE} \\times E\_{\\text{server}}. \\\]

### Modeling request usage environmental impacts

To assess the environmental impacts of the request for the usage phase, we multiply the estimated electricity consumption by the impact factor of the electricity mix, \\(F\_{\\text{em}}\\), specific to the target country and time. We use data from the [Our World in Data](<https://ourworldindata.org/electricity-mix>) for GWP impact and from the [ADEME Base Empreinte®](<https://base-empreinte.ademe.fr/>) for ADPe and PE impacts. When country-specific data is unavailable for ADPe or PE, EcoLogits uses the world default value and reports a warning in the request impacts. It gives us:

\\\[ I^\\text{u}\_{\\text{request}} = E\_{\\text{request}} \\times F\_{\\text{em}}. \\\]

#### Modeling request water consumption footprint for usage phase

To assess the Water Consumption Footprint (WCF) for the usage phase we use the modeling from [Li et al. (2025)](<https://arxiv.org/abs/2304.03271>). It uses the Water Usage Effectiveness (WUE) of both the data center \\(\\text{WUE}\_\\text{on-site}\\) and of the local electricity mix \\(\\text{WUE}\_\\text{off-site}\\). On-site data is assessed for each provider individually, whereas off-site data is averaged from each country according to the [World Resource Institute methodology](<https://www.wri.org/research/guidance-calculating-water-use-embedded-purchased-electricity>). When country-specific data is unavailable for off-site WUE, EcoLogits uses the world default value and reports a warning in the request impacts. It gives us:

\\\[ \\text{WCF}^{\\text{u}}\_\\text{request} = E\_\\text{server} \\times \[\\text{WUE}\_\\text{on-site} + \\text{PUE} \\times \\text{WUE}\_\\text{off-site}\]. \\\]

## Embodied impacts

To determine the embodied impacts of an LLM inference, we need to estimate the **hardware configuration** used to host the model and its lifetime. Embodied impacts account for resource extraction (e.g., minerals and metals), manufacturing, and transportation of the hardware.

### Modeling server embodied impacts

To estimate the embodied impacts of IT hardware, we use the [BoaviztAPI](<https://github.com/Boavizta/boaviztapi>) tool from the non-profit organization [Boavizta](<https://boavizta.org/en/>). This API embeds a bottom-up multicriteria environment impact estimation engine for embodied and usage phases of IT resources and services. We focus on estimating the embodied impacts of a server and a GPU. BoaviztAPI is an open-source project that relies on open databases and open research on environmental impacts of IT equipment.

#### Server embodied impacts without GPU

To assess the embodied environmental impacts of a high-end AI server, we use an AWS cloud instance as a reference. We selected the `p5.48xlarge` instance, as it corresponds to a server that can be used for LLM inference with eight NVIDIA H100 80GB GPU cards. The embodied impacts of this instance will be used to estimate the embodied impacts of the server without GPUs, denoted as \\(I^{\\text{e}}\_{\\text{server} \\backslash \\text{GPU}}\\).

The embodied environmental impacts of the cloud instance **(excluding GPUs)** are:

|  | Server (without GPU) |
| --- | --- |
| GWP (kgCO2eq) | \\(5700\\) |
| ADPe (kgSbeq) | \\(0.37\\) |
| PE (MJ) | \\(70,000\\) |

> [!NOTE]
>
> **Embodied impacts of the server (without GPUs)**
>
> We use as a reference the `p5.48xlarge` AWS cloud instance. With [BoaviztAPI](<https://github.com/Boavizta/boaviztapi>), we can estimate the embodied impacts of such instance with the following request:
>
> ```shell
> curl -X 'POST' \
>     'https://api.boavizta.org/v1/cloud/instance' \
>     -H 'accept: application/json' \
>     -H 'Content-Type: application/json' \
>     -d '{
>         "provider": "aws",
>         "instance_type": "p5.48xlarge"
>     }' | jq .impacts
> ```

#### GPU embodied impacts

We use results from [Lees-Perasso et al. (2026)](<https://librairie.ademe.fr/economie-circulaire-et-dechets/9103-analyse-de-cycle-de-vie-de-gpu-cartes-graphiques-pour-l-intelligence-artificielle.html>) to estimate the embodied impacts of an NVIDIA H100 80GB GPU across multiple environmental criteria. These values will be used to estimate the embodied impacts of a single GPU, denoted as \\(I^{\\text{e}}\_{\\text{GPU}}\\).

|  | NVIDIA H100 80GB |
| --- | --- |
| GWP (kgCO2eq) | \\(273\\) |
| ADPe (kgSbeq) | \\(0.00895\\) |
| PE (MJ) | \\(3721\\) |

#### Complete server embodied impacts

The final embodied impacts for the server, including the GPUs, are calculated as follows. Note that the embodied impacts of the server without GPUs are scaled by the number of GPUs required to host the model. This allocation is made to account for the fact that the remaining GPUs on the server can be used to host other models or multiple instances of the same model. As we are estimating the impacts of a single LLM inference, we need to exclude the embodied impacts that would be attributed to other services hosted on the same server:

\\\[ I^{\\text{e}}\_{\\text{server}}=\\frac{\\text{GPU}}{\\\#\\text{GPU}\_{\\text{installed}}} \\times I^{\\text{e}}\_{\\text{server} \\backslash \\text{GPU}} + \\text{GPU} \\times I^{\\text{e}}\_{\\text{GPU}}. \\\]

### Modeling request embodied environmental impacts

To allocate the server embodied impacts to the request, we use an allocation based on the hardware utilization factor, \\(\\frac{\\Delta T}{B \\times \\Delta L}\\). In this case, \\(\\Delta L\\) represents the lifetime of the server and GPU, which we fix at 3 years ([Ostrouchov et al. (2020)](<https://www.osti.gov/servlets/purl/1771896>), [tomshardware.com](<https://www.tomshardware.com/pc-components/gpus/datacenter-gpu-service-life-can-be-surprisingly-short-only-one-to-three-years-is-expected-according-to-unnamed-google-architect>)), and \\(B\\) is the batch size such as above:

\\\[ I^{\\text{e}}\_{\\text{request}}=\\frac{\\Delta T}{B \\times \\Delta L} \\times I^{\\text{e}}\_{\\text{server}}. \\\]

> [!WARNING]
>
> **Water consumption (WCF) impact is not modeled for the embodied phase due to a lack of data.**

## Supplemental material

### Data center configuration

We use public data from AI providers to their **data center configuration** such as the default **deployment location** and the **PUE** and **WUE**. The table below outlines the different hypothesis we currently use. The full details and sources are available in the [supplemental material](<https://docs.google.com/spreadsheets/d/1XkPTkrGxpwWpIVIxpVvgRJuInSZsqbndTQbFGcHhdd0/>) in the "providers" tab.

| AI Provider | Cloud Provider | Location | PUE | WUE |
| --- | --- | --- | --- | --- |
| Anthropic | AWS, Google | USA | 1.09 - 1.14 | 0.13 - 0.99 |
| Cohere | Google | USA | 1.09 | 0.99 |
| Google | Google | USA | 1.09 | 0.99 |
| HuggingFace Hub | AWS, Google | USA | 1.09 - 1.14 | 0.13 - 0.99 |
| Mistral AI | Microsoft | SWE | 1.16 | 0.09 |
| OpenAI | Microsoft | USA | 1.20 | 0.569 |
| Azure OpenAI | Microsoft | USA | 1.20 | 0.569 |

## Assumptions and limitations

To be able to estimate environmental impacts of LLMs at inference we took the approach of modeling the key components that compose the service. In this section we will list major assumptions we make when modeling environmental impacts as well as known limitations. When possible we will try to quantify the potential inaccuracies.

### On models

Two major information we are looking for is the required infrastructure to host the AI model, such as the number of GPUs as well as the energy consumption that results from doing an inference on the model.

Assuming the **required infrastructure** for open models can be relatively straightforward because the model size is known. But for proprietary models this can very be challenging given that some AI provider do not disclose any technical information on that matter. That's why we rely on estimations of parameters count for closed models, to learn more [read the dedicated section](<https://ecologits.ai/latest/methodology/proprietary_models/index.md>).

Assuming the **energy consumption** for AI models is done through benchmarking open models. We tend to rely on external sources for benchmarking, but we conduct our own experiments as well. Because of our limited capacity and the technical complexity to host very big AI models we extrapolate the consumption of smaller models to bigger models.

**Assumptions:**

- Models are deployed with vLLM backend.
- Models are quantized to 16 bits.

**Limitations:**

- We do not account for the multiple modalities of a model (only text-to-text generation).

### On hardware

We estimate the **required infrastructure** to run the service in terms of hardware. We consider that the service is hosted in the cloud on servers equipped with high-end GPUs.

**Assumptions:**

- Models are deployed on NVIDIA H100 GPUs with 80GB of memory.
- Base servers are similar to p5.48xlarge AWS cloud instances.

**Limitations:**

- We do not account for TPUs or other type of accelerators.
- We do not account for networking or storage primitives.
- We do not account for infrastructure overheads or utilization factors.

### On data centers

The AI services we model rely on high-end hardware that we consider is hosted by cloud service providers. Thus, we model data centers impacts as well and especially the overhead for cooling equipments.

We consider the PUE and WUE metrics from data centers. These values can be quite complicated to get from the providers themselves. A good amount of data is available for providers that build their own data centers (such as hyperscalers). But part of the AI workloads are also located in non-hyperscale data centers or in co-located data centers. For each data center provider, we use the PUE and WUE numbers published by them on a global average.

**Limitations:**

- We do not know precisely where are located the data centers that run AI models.
- We do not account for the specific infrastructure or way to cooldown servers in data centers.
- We do not account for the local electricity generation (private power plants) specific to the data center.
- We do not account for the overhead of the cloud provider for internal services like backing up, monitoring, or idle time.

### On impact factors

To transform physical values such as energy consumption into environmental impacts we use **impact factors**. These can be hard to estimate and precise and up-to-date data is rarely open to use.

**Assumptions:**

- Electricity mix impact factors are averaged per country. GWP coverage is based on Our World in Data, ADPe and PE values are based on ADEME Base Empreinte, and off-site WUE values are based on World Resource Institute data.

**Limitations:**

- We do not account for local electricity generation for data center or regional electricity mixes the smallest supported zone is a country.
- Some countries use world default values for ADPe, PE, or off-site WUE when country-specific data is unavailable. EcoLogits reports these cases as warnings.

### On embodied impacts

We aim at covering the largest scope possible when assessing the environmental impacts. That is why we rely extensively on the work done by [Boavizta](<https://boavizta.org/>) non-profit. Unfortunately, assessing the environmental impacts of resources extraction, hardware manufacturing, and transportation is very challenging mainly due to a lack of transparency from all the organizations that are involved. Estimations of the inaccuracies are currently not supported within Boavizta's methodology and tool ([BoaviztAPI](<https://doc.api.boavizta.org/>)).

## References

- [ML.ENERGY Leaderboard](<https://ml.energy/leaderboard/?__theme=light>) to estimate GPU energy consumption and latency based on the model architecture and number of output tokens.
- [Lees-Perasso et al. (2026)](<https://librairie.ademe.fr/economie-circulaire-et-dechets/9103-analyse-de-cycle-de-vie-de-gpu-cartes-graphiques-pour-l-intelligence-artificielle.html>) and [BoaviztAPI](<https://github.com/Boavizta/boaviztapi>) to estimate GPU and server embodied impacts and base energy consumption.
- [Our World in Data](<https://ourworldindata.org/>), [ADEME Base Empreinte®](<https://base-empreinte.ademe.fr/>) and [World Resource Institute](<https://www.wri.org/>) for electricity mix impacts per country.

## Citation

Please cite **EcoLogits** and **link to this documentation page**.

```bibtex
@article{ecologits, 
    doi = {10.21105/joss.07471}, 
    url = {https://doi.org/10.21105/joss.07471}, 
    year = {2025}, 
    publisher = {The Open Journal}, 
    volume = {10}, number = {111}, pages = {7471}, 
    author = {Rincé, Samuel and Banse, Adrien}, 
    title = {EcoLogits: Evaluating the Environmental Impacts of Generative AI}, 
    journal = {Journal of Open Source Software}
}
```

## License

**This work is licensed under [CC BY-SA 4.0](<https://creativecommons.org/licenses/by-sa/4.0/>)** [![](<https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1>)](<https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1>) [![](<https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1>)](<https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1>) [![](<https://mirrors.creativecommons.org/presskit/icons/sa.svg?ref=chooser-v1>)](<https://mirrors.creativecommons.org/presskit/icons/sa.svg?ref=chooser-v1>)
