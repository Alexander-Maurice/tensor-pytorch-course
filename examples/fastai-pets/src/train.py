from pathlib import Path

from fastai.vision.all import (
    URLs, DataBlock, ImageBlock, CategoryBlock, RandomSplitter, Resize,
    aug_transforms, get_image_files, untar_data, vision_learner, resnet18,
    accuracy, error_rate, ClassificationInterpretation,
)

from pet_labels import pet_label


def main():
    path = untar_data(URLs.PETS) / "images"
    pets = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_items=get_image_files,
        get_y=pet_label,
        splitter=RandomSplitter(valid_pct=0.2, seed=42),
        item_tfms=Resize(224),
        batch_tfms=aug_transforms(),
    )
    dls = pets.dataloaders(path, bs=32)
    dls.show_batch(max_n=9, nrows=3)
    learn = vision_learner(dls, resnet18, metrics=[accuracy, error_rate])
    learn.fine_tune(1, base_lr=1e-3)
    print("Validation:", learn.validate())
    learn.save("pets-resnet18")

    interpretation = ClassificationInterpretation.from_learner(learn)
    interpretation.plot_confusion_matrix()
    interpretation.plot_top_losses(9, nrows=3)

    Path("artifacts").mkdir(exist_ok=True)
    learn.export("artifacts/pets.pkl")


if __name__ == "__main__":
    main()
