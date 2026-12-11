import logging
import os

import numpy as np
import torch
from matplotlib import pyplot as plt

logger = logging.getLogger(__name__)


def integrand_circle(theta, model, data_dim, sig2, device):
    """Evaluate the flow density on the unit circle as a function of the angle."""
    data = torch.stack((torch.cos(theta), torch.sin(theta)), dim=1)
    data = data.to(device=device, dtype=torch.float)
    model.eval()
    with torch.no_grad():
        z_, logdet_ = model(data)
        log_prob = torch.sum(model.base_dist.log_prob(z_) + logdet_, dim=1)
        log_prob = log_prob + 0.5 * (data_dim - 1) * np.log(2 * np.pi * sig2)
        density = torch.exp(log_prob)
    return density


def load_checkpoint(output_dir, model, optimizer=None, scheduler=None, best=False):
    if best:
        filepath = os.path.join(output_dir, "checkpoint_best.pt")
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint["state_dict"])
        step = checkpoint["step"]
    else:
        filepath = os.path.join(output_dir, "checkpoint.pt")
        checkpoint = torch.load(filepath)
        model.load_state_dict(checkpoint["state_dict"])
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
        step = checkpoint["step"]
        for parameter in model.parameters():
            parameter.requires_grad = True
        logger.info("model loaded from checkpoint")
    return model, optimizer, scheduler, step


def create_filename(type_, label, args):
    run_label = f"_run{args.step}" if args.step > 0 else ""

    if args.latent_distribution is not None:
        args.dataset = args.dataset + "_" + args.latent_distribution

    if type_ == "dataset":  # Fixed datasets
        filename = f"{args.output_dir}/samples/{args.dataset}"

    elif type_ == "sample":  # Dynamically sampled from simulator
        filename = (
            f"{args.dir}/experiments/data/samples/{args.dataset}/{label}{run_label}.npy"
        )

    elif type_ == "model":
        filename = f"{args.dir}/experiments/data/models/{args.modelname}.pt"

    elif type_ == "checkpoint":
        filename = "{}/experiments/data/models/checkpoints/{}_{}_{}.pt".format(
            args.dir,
            args.modelname,
            "epoch" if label is None else "epoch_" + label,
            "{}",
        )

    elif type_ == "resume":
        for resume_label in ["D_", "C_", "B_", "A_", ""]:
            filename = f"{args.dir}/experiments/data/models/checkpoints/{args.modelname}_epoch_{resume_label}last.pt"
            if os.path.exists(filename):
                return filename

        raise FileNotFoundError(
            f"Trying to resume training from {filename}, but file does not exist"
        )

    elif type_ == "training_plot":
        filename = "{}/experiments/figures/training/{}_{}_{}.pdf".format(
            args.dir, args.modelname, "epoch" if label is None else label, "{}"
        )

    elif type_ == "learning_curve":
        filename = f"{args.dir}/experiments/data/learning_curves/{args.modelname}.npy"

    elif type_ == "results":
        trueparam_name = (
            ""
            if args.trueparam is None or args.trueparam == 0
            else f"_trueparam{args.trueparam}"
        )
        filename = f"{args.dir}/experiments/data/results/{args.modelname}_{label}{trueparam_name}.npy"

    elif type_ == "mcmcresults":
        trueparam_name = (
            ""
            if args.trueparam is None or args.trueparam == 0
            else f"_trueparam{args.trueparam}"
        )
        chain_name = f"_chain{args.chain}" if args.chain > 0 else ""
        filename = f"{args.dir}/experiments/data/results/{args.modelname}_{label}{trueparam_name}{chain_name}.npy"

    elif type_ == "timing":
        filename = "{}/experiments/data/timing/{}_{}_{}_{}_{}_{}{}.npy".format(
            args.dir,
            args.algorithm,
            args.outerlayers,
            args.outertransform,
            "mlp" if args.outercouplingmlp else "resnet",
            args.outercouplinglayers,
            args.outercouplinghidden,
            run_label,
        )
    elif type_ == "paramscan":
        filename = (
            f"{args.dir}/experiments/data/paramscan/{args.paramscanstudyname}.pickle"
        )

    else:
        raise NotImplementedError

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    return filename


def create_modelname(args):
    run_label = f"_run{args.i}" if args.i > 0 else ""
    appendix = "" if args.modelname is None else "_" + args.modelname

    try:
        if args.truth:
            if args.dataset in ["spherical_gaussian", "conditional_spherical_gaussian"]:
                args.modelname = f"truth_{args.dataset}_{args.truelatentdim}_{args.datadim}_{args.epsilon:.3f}{appendix}{run_label}"
            else:
                args.modelname = f"truth_{args.dataset}{appendix}{run_label}"
            return
    except Exception:
        logger.debug("Could not build truth model name, using fallback.", exc_info=True)

    if args.dataset in ["spherical_gaussian", "conditional_spherical_gaussian"]:
        args.modelname = "{}{}_{}_{}_{}_{}_{:.3f}{}{}".format(
            args.algorithm,
            "_specified" if args.specified else "",
            args.modellatentdim,
            args.dataset,
            args.truelatentdim,
            args.datadim,
            args.epsilon,
            appendix,
            run_label,
        )
    else:
        args.modelname = "{}{}_{}_{}{}{}".format(
            args.algorithm,
            "_specified" if args.specified else "",
            args.modellatentdim,
            args.dataset,
            appendix,
            run_label,
        )


def nat_to_bit_per_dim(dim):
    if isinstance(dim, (tuple, list, np.ndarray)):
        dim = np.product(dim)
    logger.debug("Nat to bit per dim: factor %s", 1.0 / (np.log(2) * dim))
    return 1.0 / (np.log(2) * dim)


def sum_except_batch(x, num_batch_dims=1):
    reduce_dims = list(range(num_batch_dims, x.ndimension()))
    return torch.sum(x, dim=reduce_dims)


def array_to_image_folder(data, folder):
    for i, x in enumerate(data):
        x = np.clip(np.transpose(x, [1, 2, 0]) / 256.0, 0.0, 1.0)
        if i == 0:
            logger.debug("x: %s", x)
        plt.imsave(f"{folder}/{i}.jpg", x)
