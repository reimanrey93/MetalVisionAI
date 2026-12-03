"""Validate the dataset and GPU data pipeline."""

from pathlib import Path
import time

import torch
import yaml

from torch.utils.data import DataLoader

from src.data.severstal import SeverstalDataset


def main():

    with open("configs/baseline_unet.yaml") as file:
        config = yaml.safe_load(file)

    torch.manual_seed(config["project"]["seed"])

    data = config["data"]
    training = config["training"]

    datasets = {}

    for split in ["train", "val", "test"]:

        dataset = SeverstalDataset(
            data_root=data["root"],
            split_file=Path(data["splits"]) / f"{split}.csv",
            training=(split == "train")
        )

        datasets[split] = dataset

        sample = dataset[0]

        assert sample["image"].shape == (3, 256, 1600)
        assert sample["mask"].shape == (4, 256, 1600)
        assert torch.isfinite(sample["image"]).all()

        assert torch.all(
            (sample["mask"] == 0) |
            (sample["mask"] == 1)
        )

        print(f"\n=== {split.upper()} ===")
        print("Samples:", len(dataset))
        print("Image:", sample["image"].shape)
        print("Mask:", sample["mask"].shape)
        print("Image ID:", sample["image_id"])
        print("Labels:", sample["labels"].tolist())

        # Verify a known defective image against CSV labels.
        positive_idx = dataset.samples.index[
            dataset.samples["normal"] == 0
        ][0]

        # Use non-augmented data for exact label verification.
        raw_dataset = SeverstalDataset(
            data_root=data["root"],
            split_file=Path(data["splits"]) / f"{split}.csv",
            training=False
        )

        positive = raw_dataset[positive_idx]

        expected = torch.tensor(
            raw_dataset.samples.iloc[positive_idx][
                ["class_1", "class_2", "class_3", "class_4"]
            ].tolist(),
            dtype=torch.float32
        )

        assert torch.equal(positive["labels"], expected)
        print("Mask-label consistency: OK")

    loader = DataLoader(
        datasets["train"],
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=training["num_workers"],
        pin_memory=torch.cuda.is_available()
    )

    device = torch.device(
        f"cuda:{training['gpu']}"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("\n=== BATCH TEST ===")
    print("Device:", device)

    start = time.perf_counter()
    total_images = 0

    for i, batch in enumerate(loader):

        images = batch["image"].to(
            device, non_blocking=True
        )

        masks = batch["mask"].to(
            device, non_blocking=True
        )

        if i == 0:
            print("Batch images:", images.shape)
            print("Batch masks:", masks.shape)
            print("Image dtype:", images.dtype)
            print("Mask dtype:", masks.dtype)

        total_images += images.shape[0]

        if i >= 19:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    print("\n=== PIPELINE PERFORMANCE ===")
    print("Images processed:", total_images)
    print("Elapsed seconds:", round(elapsed, 3))
    print("Images/sec:", round(total_images / elapsed, 2))

    if device.type == "cuda":
        print(
            "GPU allocated memory (MB):",
            round(torch.cuda.memory_allocated(device) / 1024**2, 2)
        )

    print("\nAll DataLoader checks passed.")


if __name__ == "__main__":
    main()
