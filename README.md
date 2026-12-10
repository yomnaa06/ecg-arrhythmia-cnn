# ECG arrhythmia classification with a 1D CNN

I built this project to see how small a neural network can be while still classifying heartbeats reliably. The model has about 61,000 parameters and reaches 98.6% accuracy and a macro-F1 of 0.914 on the MIT-BIH heartbeat test set. The exported TFLite file is 78 KB. This is a learning project, not a medical tool.

## Data

I used the ECG Heartbeat Categorization Dataset from Kaggle, which is a processed version of the MIT-BIH Arrhythmia Database. Each row is one heartbeat (187 values scaled between 0 and 1) with one of five labels from the AAMI standard: N (normal), S (supraventricular), V (ventricular), F (fusion) and Q (unknown).

There are 87,554 beats for training and 21,892 for testing. I kept 15% of the training beats aside as a validation set. The files are not in this repository, you can download `mitbih_train.csv` and `mitbih_test.csv` from Kaggle.

The classes are very unbalanced. About 83% of the beats are normal and there are only 641 fusion beats in the training set. A model that always answers "normal" would already get around 83% accuracy, so I look at per-class recall and macro-F1 instead of accuracy alone.

## Model

Three blocks of Conv1D (32, 64 and 128 filters, kernel size 5), each followed by batch normalization and max pooling. Then global average pooling, dropout of 0.3, a dense layer of 64 units and a softmax over the 5 classes. I trained it with Adam (learning rate 1e-3) and a batch size of 256, for up to 30 epochs, halving the learning rate when the validation loss stopped improving.

## Results

Evaluated once on the test set (21,892 beats):

| Class | Precision | Recall | F1 | Beats |
|---|---|---|---|---|
| N (normal) | 0.988 | 0.997 | 0.993 | 18118 |
| S (supraventricular) | 0.940 | 0.728 | 0.821 | 556 |
| V (ventricular) | 0.973 | 0.960 | 0.966 | 1448 |
| F (fusion) | 0.828 | 0.772 | 0.799 | 162 |
| Q (unknown) | 0.996 | 0.991 | 0.994 | 1608 |

Overall accuracy is 0.986 and macro-F1 is 0.914. After converting the model to TFLite with dynamic range quantization, accuracy stays at 0.986 and macro-F1 is 0.916, so the conversion cost nothing measurable.

![Confusion matrix](results/confusion_matrix.png)
![Training curves](results/training_curves.png)

The weak classes are S and F, with a recall of about 0.73 and 0.77. F has only 162 test beats, so its numbers move a lot with small changes.

## Do class weights help?

My first model used softened class weights, because I assumed weighting would help the rare classes. It got a macro-F1 of 0.837, so I tested the assumption properly: three settings, two random seeds each, and I chose the setting using the validation set so the test set stayed untouched. The table shows the mean of the two seeds.

| Class weights | Val macro-F1 | Test macro-F1 | Test accuracy | Recall S | Recall F |
|---|---|---|---|---|---|
| none | 0.922 | 0.913 | 0.985 | 0.736 | 0.759 |
| softened (square root) | 0.880 | 0.866 | 0.971 | 0.678 | 0.731 |
| full balanced | 0.793 | 0.790 | 0.942 | 0.781 | 0.889 |

I was wrong: no weights gave the best macro-F1, and it was also the most stable. Between the two seeds, no weights moved from 0.914 to 0.911, while full weights moved from 0.836 to 0.744. Full weights do give the best recall on S and F, but the model then calls many normal beats abnormal, which lowers precision. If missing an abnormal beat matters more than false alarms, that trade-off could still be the better choice. With only two seeds I would not read much into the small differences.

## Limits

The CSV files do not contain patient identifiers, so I could not check or enforce a split by patient. If beats from the same patient are in both the training and the test set, my scores are probably higher than they would be on new patients. I would like to redo the evaluation on the raw PhysioNet records with a patient-wise split.

Each beat is also classified alone. Supraventricular beats are mostly recognized by arriving earlier than expected, and a single beat does not show that. I think this is part of why S is the weakest class, but I have not tested it.

## Using the model

```python
import numpy as np, tensorflow as tf

interp = tf.lite.Interpreter(model_path="models/ecg_cnn.tflite")
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]

beat = np.zeros((1, 187, 1), dtype=np.float32)   # replace with a real beat
interp.set_tensor(inp["index"], beat)
interp.invoke()
probs = interp.get_tensor(out["index"])[0]
print(dict(zip(["N", "S", "V", "F", "Q"], probs.round(3))))
```

To retrain, install `requirements.txt` and run `notebook/ecg_arrhythmia_cnn.ipynb` in Google Colab with the two CSV files in your Drive.

## Files

- `notebook/` training and evaluation
- `models/` the Keras model and the TFLite model
- `results/` confusion matrix, training curves and the class-weight experiment

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 2001.
- Kachuee M, Fazeli S, Sarrafzadeh M. ECG Heartbeat Classification: A Deep Transferable Representation. IEEE ICHI, 2018.

Yomna Dhouib
