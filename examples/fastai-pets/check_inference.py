from fastai.vision.all import load_learner

from pet_labels import pet_label  # noqa: F401 — нужен для восстановления Learner

learn = load_learner("artifacts/pets.pkl", cpu=True)
print(learn.dls.vocab)
print(learn.predict("test.jpg"))
