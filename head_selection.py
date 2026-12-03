"""Head choices shared by the inference commands."""

HEADS = ("sigmoid", "additive", "relu")


def add_head_argument(parser):
    parser.add_argument("--head", choices=("ensemble", *HEADS), default="ensemble",
                        help="Average all three head scores (default), or use one trained head.")
