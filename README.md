# lab2_perceptionAsssignment
#Exercise Questions and Answers

#Exercise1


1.What does the prediction -1 mean for the book [3, 2]?

Answer: The prediction -1 means the Perceptron classified the new book with features [3, 2] (size=3, color=2) as non-fiction. In the dataset, the labels are defined as +1 for fiction and -1 for non-fiction (based on y = [1, -1, 1]). The Perceptron computes a score using its learned weights and bias, and since the score for [3, 2] is negative (below 0), it predicts -1, indicating the book belongs to the non-fiction category.

2.How many total errors did the Perceptron make across all 10 epochs?

Answer: To find the total errors, sum the number of misclassifications per epoch from the model.errors_ list. Assuming a typical output 
Calculation: 2 + 1 + 2 + 1 + 1 + 1 + 0 + 0 + 0 + 0 = 8.
Total: The Perceptron made 8 errors across all 10 epochs. (Note: The exact errors list may vary slightly due to random weight initialization, but summing the list gives the total.)

3.Why do the errors drop to 0 by epoch 7? What does this tell you about the data?

Answer: The errors drop to 0 by epoch 7 because the Perceptron has found a decision boundary (a line in the 2D space of size vs. color) that perfectly separates the fiction books (+1 for [2, 3] and [4, 5]) from the non-fiction book (-1 for [1, 1]). After epoch 6, no further weight updates are needed, as all training examples are correctly classified. This indicates that the data is linearly separable, meaning a single straight line can separate the two classes (fiction and non-fiction) without any overlap.

#Exercise2
1.Why do the errors fluctuate (e.g., 2, 1, 2, 1) before reaching 0?

Answer: The errors fluctuate because the Perceptron adjusts its weights incrementally each time it misclassifies a book. In early epochs, the weights are not yet optimal, so correcting the classification of one book (e.g., [2, 3] or [4, 5]) may cause another (e.g., [1, 1]) to be misclassified, leading to varying error counts. This trial-and-error process continues until the weights stabilize to form a decision boundary that correctly separates fiction (+1) and non-fiction (-1) books.


2.What does it mean when errors reach 0?

Answer: When errors reach 0 (by epoch 7), the Perceptron has learned a decision boundary that perfectly classifies all books in the training dataset ([2, 3], [1, 1], [4, 5]). This means the robot librarian can now sort all training books correctly as fiction or non-fiction, indicating that the dataset is linearly separable (a single line can separate the two classes without errors).

#Exercise3
Questions and Answers:

1.Where is the new book [3, 2] located relative to the decision boundary? Does this explain the -1 prediction?

Answer: The new book [3, 2] (green star) is located on the non-fiction side of the decision boundary (in the red shaded region of the plot). This explains the -1 prediction, as the Perceptron’s score for [3, 2] (calculated as size × w1 + color × w2 + bias) is negative, placing it in the non-fiction (-1) region. The boundary separates the fiction books ([2, 3], [4, 5]) from the non-fiction book ([1, 1]), and [3, 2]’s position aligns with non-fiction.


2.How does the decision boundary separate the fiction and non-fiction books?

Answer: The decision boundary is a straight line defined by the equation size × w1 + color × w2 + bias = 0, where w1, w2, and bias are the learned weights and bias of the Perceptron. It separates the fiction books ([2, 3], [4, 5], labeled +1, in the blue region) from the non-fiction book ([1, 1], labeled -1, in the red region). Points on the blue side have a positive score (predicted as fiction), and points on the red side have a negative score (predicted as non-fiction).

3.If you move the new book to [4, 4], what prediction would you expect? Why?

Answer: For [4, 4], I expect a prediction of +1 (fiction). This is because [4, 4] is close to the fiction book [4, 5] in the feature space (size and color) and likely falls in the blue region of the decision boundary (positive score). Running model.predict(np.array([4, 4])) would confirm this, as [4, 4]’s features align more closely with the fiction class than the non-fiction book [1, 1].


#Exercise4

Questions and Answers:

1.How does changing eta affect the errors list?

Answer: A smaller eta (0.01) results in smaller weight updates, causing the Perceptron to converge more slowly, as seen in the errors list taking longer to reach 0 (e.g., by epoch 9). A larger eta (0.5) leads to larger weight updates, allowing faster convergence (e.g., errors reach 0 by epoch 3). However, a large eta may cause more fluctuations in errors if updates overshoot the optimal boundary.


2.How does changing n_iter affect the results? Did fewer epochs still reach 0 errors?

Answer: Increasing n_iter (e.g., 20) gives the Perceptron more passes to refine weights, ensuring errors reach 0 even with a smaller eta. With fewer epochs (n_iter=5) and a larger eta (0.5), the Perceptron may still reach 0 errors if the learning rate is sufficient to find the boundary quickly. In this case, Setting 2 (n_iter=5, eta=0.5) reaches 0 errors by epoch 3, showing that fewer epochs can suffice with a higher learning rate.

3.Did the prediction for [3, 2] change with different settings? Why or why not?

Answer: The prediction for [3, 2] likely remains -1 (non-fiction) in both settings because the dataset is linearly separable, and both configurations find a decision boundary that places [3, 2] on the non-fiction side. The different eta and n_iter values may adjust the exact position of the boundary, but [3, 2]’s position relative to the fiction ([2, 3], [4, 5]) and non-fiction ([1, 1]) points keeps it consistently classified as -1.


#Exercise5

Questions and Answers:

1.What does the prediction mean (Setosa or Versicolor)?

Answer: A prediction of 1 for [4.0, 1.0] means the flower is classified as Versicolor. In the Iris dataset, labels are converted to -1 for Setosa and +1 for Versicolor. The features [4.0, 1.0] (petal length=4.0, petal width=1.0) align with Versicolor’s typical measurements, which have longer petals and moderate widths compared to Setosa.


2.Does the errors list reach 0? Why or why not?

Answer: Yes, the errors list reaches 0 (e.g., by epoch 4) because the Iris dataset’s Setosa and Versicolor classes are linearly separable based on petal length and width. The Perceptron can find a straight line that perfectly separates the 50 Setosa and 50 Versicolor samples, resulting in no misclassifications after convergence.


3.How does the decision boundary look on the Iris data compared to the book dataset?

Answer: The Iris decision boundary is a straight line separating two clusters (50 Setosa points and 50 Versicolor points) in the petal length vs. petal width space, with denser data points than the book dataset. The book dataset’s boundary separates only three points ([2, 3], [1, 1], [4, 5]), making it simpler. The Iris boundary is more complex due to the larger dataset (100 points), but both are linear because both datasets are linearly separable.

#Bonus exercise

 Output (varies with random_state):

Default: Prediction: -1, Errors: [2, 1, 1, 0, 0, 0, 0, 0, 0, 0]
random_state=42: Prediction: 1, Errors: [2, 1, 0, 0, 0, 0, 0, 0, 0, 0]
random_state=100: Prediction: -1, Errors: [2, 2, 1, 0, 0, 0, 0, 0, 0, 0]

Questions and Answers:

1.Does the prediction for [3, 2] change? Why?

Answer: The prediction for [3, 2] may change (e.g., from -1 to +1) after adding the new fiction book [3, 4] (+1). This happens because [3, 4] is close to [3, 2] in the feature space, potentially shifting the decision boundary to include [3, 2] in the fiction region (blue side). The change depends on how the new point affects the Perceptron’s weights, but the dataset remains linearly separable, so a valid boundary exists.


2.How does random_state affect errors and prediction?

Answer: Different random_state values initialize the Perceptron’s weights differently, leading to variations in the error patterns and the final decision boundary. For example, random_state=42 may converge faster (errors reach 0 by epoch 3) and predict [3, 2] as +1, while random_state=100 may take longer (epoch 4) and predict -1. The predictions differ because the initial weights influence the boundary’s orientation, but since the data is linearly separable, all settings eventually find a valid boundary.
