# Chest Xray Classifier
A ResNet model which detects whether or not someone has pneumonia from an X-ray of their chest, where I investigated why the model was misclassifying so many normal class x-ray images as pneumonia x-rays, causing a low normal recall score.

# Dataset -> Chest X-Ray Images (Pneumonia), link on line below
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
5,863 images

# Weights
https://www.kaggle.com/datasets/shasiliadisa/my-weights

# Final results
![Confusion matrix of validation data](images/final_validation_plot.png)
 VALIDATION
 ```
              precision    recall  f1-score   support

      Normal       0.97      0.96      0.97       203
   Pneumonia       0.99      0.99      0.99       594

    accuracy                           0.98       797
   macro avg       0.98      0.98      0.98       797
weighted avg       0.98      0.98      0.98       797
```
![Confusion matrix of test data](images/final_testing_plot.png)
TESTING
```
             precision    recall  f1-score   support

      Normal       0.99      0.59      0.74       234
   Pneumonia       0.80      0.99      0.89       390

    accuracy                           0.84       624
   macro avg       0.89      0.79      0.82       624
weighted avg       0.87      0.84      0.83       624
```
# Note
Normal recall is around 0.59-0.62 across test runs.

# Key Findings
Model adapts well to unseen images from validation, scoring 96% on the normal class, but drops to around 60% on the test set. There is slight overfitting (100% on training vs 96% normal recall on validation), but too little to explain the drop to 60%. There was also patient leakage, where patients repeated across data splits, but fixing this had no real effect on scores. Therefore, these findings point to test images differing from training and validation images, as the model generalises well to new patients from the exact same source.


# Investigation

```
Results:              precision    recall  f1-score   support

      normal          0.93      0.59      0.73       234
   pneumonia          0.80      0.97      0.88       390

    accuracy                              0.83       624
   macro avg          0.87      0.78      0.80       624
weighted avg          0.85      0.83      0.82       624
```
From these scores, we can see that the normal class has a recall score of 59% whereas the pneumonia class has a score of 97%, suggesting to me that the dataset could be imbalanced. To test this, I am going to calculate the imbalance and weights for the 2 classes. Then I will pass these weight values in a tensor where it will be passed into the cross entropy function to penalize the corresponding loss accordingly, rather than treating those two losses the same. Here are the results after including weights:
```
Results:               precision    recall  f1-score   support

          normal       0.94      0.58      0.72       234
       pneumonia       0.80      0.98      0.88       390

        accuracy                           0.83       624
       macro avg       0.87      0.78      0.80       624
    weighted avg       0.85      0.83      0.82       624
 ```
From this, we can observe that these results are actually very similar to the results of the classification report with no weights included, meaning that this did not solve the problem and the data being imbalanced is not the problem.

One thing the recall problem could be is the ResNet hidden layers being frozen. The ResNet model was trained with millions of random images in various categories, and because of this, the features of different X-ray images may not be picked up effectively in the last layers of the model, especially the output layer.

The fix - I am going to unfreeze the backbone layers to make sure the layers are actually learning the different features from the X-rays. However, before doing this I need to make sure the layers are still frozen whilst initialising the output head and its parameters, to ensure that it won't pass noise into the backbone and compute wild gradients. For the output layer, I will only run this for 3 epochs as it's just a single layer, and 5 epochs for the backbone to prevent overfitting.
```
Results:               precision    recall  f1-score   support

      normal           0.99         0.61      0.75       234
   pneumonia           0.81         0.99      0.89       390

    accuracy                                 0.85       624
   macro avg           0.90        0.80      0.82       624
weighted avg           0.88        0.85      0.84       624
```


From these results, I can see that there is improvement overall, as the precision for the normal class and recall for pneumonia are almost perfect. The normal recall still isn't good enough; however, it is moving in the right direction with a 0.03 increase. Overall, we can see the model is biased towards pneumonia.


Update - the small increase in normal recall was because I didn't set a random seed; recall for the normal class is 60%.
In the context of a medical screening tool, this is the better trade-off compared to the pneumonia recall being 60%, as that would mean that 40% of patients suffering with pneumonia would be told that their chest x-rays are normal, leading to worsening health complications.

Initially I believed one of the issues could've been a class imbalance with the data, however this cannot be the case as recall is computed within a single class, unlike precision, which is calculated across the two classes, so the proportion of images is not the problem.


So I think the issue points to one of two problems: there is overfitting and the model is fitting the pneumonia X-ray images too closely (due to the accuracy being 85% and average loss being low), or there is a difference between the training images vs the test images. These issues are not mutually exclusive.

One fix I will now make is actually splitting the training data between training data and validation data in an 85/15 split.
After that, I can then propose an experiment from the results of validation and testing to identify the problem:

If validation results are poor and test results are poor -> the problem is overfitting.
If validation is good and test results are poor -> the problem is that the test images are different to the training and validation images.


Down below you can see there are repeats of patients 1000,1003,1004,1005,1010. This means that there is most likely data leakage, as there are probably images of the same patients across the training and validation splits. This could be the reason recall is high during validation, as the model can just remember what the last image from the same patient looked like, and conclude it is the same class without actually inspecting the features. So, I need to implement a patient-level split ensuring the same patient's x-rays are on one split and not in both.

![xrays](images/training_data_xrays.png)

Here is another image showing part of the imgs attribute of the ImageFolder object total_train_ds, showing each image's file path and what class it is in, and containing sequences of 4-digit numbers. From inference, the first 4-digit sequence appears to be a different number assigned to each patient, a patient ID number if you will. Then the path is typically followed by 0001 for images, where some are then followed by 0002 (still not quite sure what that means), and the unique number is preceded by the letters 'IM'. The main point of analysing this attribute is to inspect this unique number. If we can find two images with the same number, we can make sure that the two images are kept in the same split and not mixed into both. Now, some of the images have the same patient ID, but one is marked 'IM' and the other 'NORMAL2'. Although I'm not sure what this discrepancy means, I will still put those images in the same split as that is much better than putting them into different splits.


![filenames](images/Screenshot_2026-11-15_191422.png)

Now to check if patient leakage is inflating scores, I will implement a patient split instead of a random split. This will be done by taking those unique patient IDs from the filenames and using the GroupShuffleSplit function from scikit-learn to organise them into training and validation splits in terms of their indices. By doing so, we can now get the corresponding index to the ID from the patient_ids variable. Now we have the image and its path from the dataset and its index, to then create different subsets for training and validation and use it for training. 

This time, I expect the normal recall for validation to decrease, as it would mean the model isn't taking shortcuts to classify images.

After running, validation normal recall is still 0.96-0.98, meaning that the patient leakage across splits didn't actually affect scores.

Therefore, I can conclude that there are differences between the training and test images.

# Grad-CAM

For correctly predicted normals, the model looks outside the lungs in the bottom corners, neck and top left corner for 3 of 5 images. But if a doctor looked at the x-rays they would not look in the corners or the neck of the patient, suggesting that the model is using shortcut learning. For pneumonia predicted correctly or incorrectly, it looks inside the lungs, where it's looking mostly in the patient's right lung in the image for correctly predicted pneumonias. The model for misclassified normals looks in the upper region of the lungs around the heart. However, as there are only 5 images per group, there aren't enough images to ensure the pattern is consistent throughout all images.

Normal heatmap predicted Normal

![Normal heatmap predicted Normal](images/gradcam_184_Normal_pred_Normal.png)

Normal heatmap predicted Pnuemonia

![Normal heatmap predicted Pnuemonia](images/gradcam_219_Normal_pred_Pneumonia.png)

Pneumonia heatmap predicted Pnuemonia

![Pneumonia heatmap predicted Pnuemonia](images/gradcam_409_Pneumonia_pred_Pneumonia.png)


# Limitations

Final results are from a single run and will slightly change after running again due to GPU non-determinism, even after setting a random seed.

Some files for the normal class start with 'IM-' and others with 'NORMAL2-IM-', with no explanation given as to why, so I just treated image paths with the same number trailing after it as the same patient.

Only 5 heatmaps per group, so I cannot be absolutely sure the patterns discovered hold throughout all images.

# Next Steps
Add cross-dataset generalisation

How to run -> Open pneumoniaV2.ipynb as a Kaggle notebook, uploading from GitHub, then attach both datasets (the X-rays and the weights) and run all cells.



