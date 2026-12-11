# ECG arrhythmia classification with a 1D CNN

I built this project to see how small a neural network can be while still classifying heartbeats reliably, and then to check whether the good scores survive on patients the model has never seen. The model has about 61,000 parameters. On the usual random train/test split it reaches 98.6% accuracy and a macro-F1 of 0.914, and the exported TFLite file is 78 KB. On a split by patient, the same kind of model falls to a macro-F1 of about 0.42. Both results are below, because the second one is the more important.

This is a learning project, not a medical tool.

## Part 1: the model on the Kaggle dataset

### Data

I used the ECG Heartbeat Categorization Dataset from Kaggle, a processed version of the MIT-BIH Arrhythmia Database. Each row is one heartbeat (187 values scaled between 0 and 1) with one of five labels from the AAMI standard: N (normal), S (supraventricular), V (ventricular), F (fusion) and Q (unknown). There are 87,554 beats for training and 21,892 for testing, and I kept 15% of the training beats as a validation set. The files are not in this repository, you can download `mitbih_train.csv` and `mitbih_test.csv` from Kaggle.

The classes are very unbalanced. About 83% of the beats are normal and there are only 641 fusion beats in the training set, so I look at per-class recall and macro-F1 and not at accuracy alone.

### Model

Three blocks of Conv1D (32, 64 and 128 filters, kernel size 5), each followed by batch normalization and max pooling. Then global average pooling, dropout of 0.3, a dense layer of 64 units and a softmax over the 5 classes. Adam with learning rate 1e-3, batch size 256, up to 30 epochs, halving the learning rate when the validation loss stops improving.

### Results

Evaluated once on the test set (21,892 beats):

| Class | Precision | Recall | F1 | Beats |
|---|---|---|---|---|
| N (normal) | 0.988 | 0.997 | 0.993 | 18118 |
| S (supraventricular) | 0.940 | 0.728 | 0.821 | 556 |
| V (ventricular) | 0.973 | 0.960 | 0.966 | 1448 |
| F (fusion) | 0.828 | 0.772 | 0.799 | 162 |
| Q (unknown) | 0.996 | 0.991 | 0.994 | 1608 |

Accuracy is 0.986 and macro-F1 is 0.914. After converting the model to TFLite with dynamic range quantization, accuracy stays at 0.986 and macro-F1 is 0.916, for a file of 78 KB.

![Confusion matrix](results/confusion_matrix.png)
![Training curves](results/training_curves.png)

### Do class weights help?

My first model used softened class weights because I assumed weighting would help the rare classes. It got a macro-F1 of 0.837, so I tested the assumption: three settings, two seeds each, choosing the setting on the validation set. The table shows the mean of the two seeds.

| Class weights | Val macro-F1 | Test macro-F1 | Test accuracy | Recall S | Recall F |
|---|---|---|---|---|---|
| none | 0.922 | 0.913 | 0.985 | 0.736 | 0.759 |
| softened (square root) | 0.880 | 0.866 | 0.971 | 0.678 | 0.731 |
| full balanced | 0.793 | 0.790 | 0.942 | 0.781 | 0.889 |

I was wrong: no weights gave the best macro-F1 and the most stable results. Full weights give the best recall on S and F, but the model then calls many normal beats abnormal. The final model uses no class weights.

## Part 2: does it work on new patients?

The Kaggle files do not say which patient each beat comes from, so beats of the same patient can be in both the training and the test set. To check how much that matters, I went back to the raw MIT-BIH recordings on PhysioNet and built my own beat dataset: lead MLII, resampled to 125 Hz, 187 samples around each annotated beat (1.5 seconds, so a window can also contain the neighbouring beats), each beat scaled to 0-1, and the same AAMI classes. The Q class has only 8 training and 7 test beats in this data (most Q beats come from paced recordings, which are excluded by convention), so I dropped it and worked with four classes.

I trained the same model on exactly the same beats in two ways, with three random seeds each:

- a random split of all beats (test set of a similar size as below);
- a split by patient, using the standard 22 + 22 record split from the literature (de Chazal et al.): train on the first 22 records, test on the other 22. For early stopping, 20% of the training records were held out as whole patients.

| Split | Macro-F1 | Accuracy | Recall S | Recall V | Recall F |
|---|---|---|---|---|---|
| Random | 0.909 ± 0.004 | 0.988 | 0.830 | 0.963 | 0.698 |
| By patient | 0.422 ± 0.009 | 0.909 | 0.010 | 0.728 ± 0.092 | 0.003 |

On unseen patients the model almost completely misses S and F. Its accuracy of 0.909 sounds good, but 89% of the test beats are normal, so it is only about two points above a model that always answers "normal".

### Where it fails

I trained one model and looked at every test patient separately. The beats are not spread out evenly: 1,382 of the 1,837 S beats in the test set come from a single record (232), and 362 of the 388 F beats come from another (213). So my S and F scores mostly describe what happens on two patients. It is not only record 232 though: on the other 21 test records, the model finds 8 of 455 S beats. In the training data S is also thin (865 beats, 44% from one record). The model is good on normal beats in almost every patient, so I do not think the signal processing is broken. V beats work well in some patients (392 of 396 in record 221) and poorly in others (129 of 362 in record 228).

### Things I tried

I thought the model might fail on S because global average pooling throws away where things are in the window, and S beats are defined by arriving early. I tested three changes on the patient split, with three seeds each: flatten the features instead of averaging, add four timing features (the interval before and after the beat, and each relative to the recent average), or both. The original model is the baseline.

| Variant | Macro-F1 | Accuracy | Recall S | Recall V | Recall F |
|---|---|---|---|---|---|
| Baseline (average pooling) | 0.422 ± 0.009 | 0.909 | 0.010 | 0.728 ± 0.092 | 0.003 |
| Flatten | 0.447 ± 0.111 | 0.875 | 0.073 ± 0.073 | 0.766 ± 0.190 | 0.360 ± 0.313 |
| Timing features | 0.477 ± 0.117 | 0.932 | 0.150 ± 0.260 | 0.867 ± 0.038 | 0.005 ± 0.009 |
| Both | 0.414 ± 0.083 | 0.852 | 0.069 ± 0.118 | 0.924 ± 0.059 | 0.186 ± 0.190 |

The honest summary is that none of these fixed the problem reliably. The averages of macro-F1 are all within the noise of the baseline. For S and F the results depend on the random seed: with timing features, S recall was 0, 0 and 0.45 in the three runs. What does look consistent is that the timing features improve V detection (0.73 to 0.87 or higher) and overall accuracy. These variants were compared on the test patients only, so I did not use them to choose a final model, and I did not retrain the released model with them.

## Limits and what I conclude

- Scores on a random split of this dataset overestimate performance on new patients, and by a lot for the rare classes. Do not trust the Part 1 numbers as a statement about real use.
- The released model (in `models/`) is the one from Part 1, trained on the Kaggle random split. It should not be used to make any decision about a person.
- The test patients are few, and the S and F results depend on two of them, so those numbers are very noisy. Three seeds is also a small number.
- I only tested one input window and one small architecture. Better patient-wise results probably need more training patients for S and F, class-aware training tested on the patient split, or a different approach, and I did not get that far.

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

To retrain, install `requirements.txt` and run the notebooks in Google Colab. Part 2 downloads the raw records with the `wfdb` package.

## Files

- `notebook/` the training notebook (Part 1) and the patient-wise evaluation (Part 2)
- `models/` the Keras model and the TFLite model
- `results/` figures and the csv files of the experiments

## References

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Engineering in Medicine and Biology Magazine, 2001.
- Kachuee M, Fazeli S, Sarrafzadeh M. ECG Heartbeat Classification: A Deep Transferable Representation. IEEE ICHI, 2018.
- de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Transactions on Biomedical Engineering, 2004.

Yomna Dhouib
