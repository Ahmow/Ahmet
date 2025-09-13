# Tag 2 Preprocessing

Vorlesung

https://pieriantraining.com/complete-guide-to-feature-scaling-in-scikit-learn/

https://medium.com/@WojtekFulmyk/one-hot-encoding-a-brief-explanation-8c5daec395e3

## Erläterungen

https://stats.stackexchange.com/questions/453211/using-standardscaler-function-of-scikit-learn-library

Not limited to scikit-learn, standardization does not convert 
features/variables into a normal distribution. It just subtracts the 
mean and divides by the standard deviation. The resulting feature will 
have a mean 0

and a variance 1

. This has nothing to do with normal distribution.

In essence, the following affine transform doesn't convert random variables into normal RV:

https://medium.com/analytics-vidhya/standardscaler-and-normalization-with-code-and-graph-ba220025c054

Deep learning algorithms often call for zero mean and unit variance. Regression-type algorithms also benefit from normally distributed data with small sample sizes.

StandardScaler does distort the relative distances between the feature values

https://www.kaggleusercontent.com/kf/120043930/eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..W4dJctCVTTV8nG8T4pWYMQ.J9Ig_DhieMpGhoB-_GTwWQYJ2nHkIgx-7LSGskKGnbxvEnCy1CscJFqFt31WSwuoQ9uRnC6w1vqLI0di0UL4iWVQzhxcDeKaOTIAwbBvAuTbbfMFqsGfYZqDzYK8N1neHQQm_wiW7blVnQskYnxx1b4bk9MgGulXzpRsHxJDjF5z_gT1vj3qj45sh5EgabHHGS8S4QCDf5xTgrwZSmCFciqaUerLL0ROY1N5tkW2_JBPF5LCjFZQ7-OB67jMMBolc1JBz9sj2Fl7TmLrTYW1Y2HfoVd5tK9g29V5nhsYnjo48GR0g-2T6xYj--lAv9XTw9BaxNMSSg0vrIT3m8_JyZS2hWravxwh2qKvJLRbF-RvmcLEBUdmo812HC4wG9CW-DgQuR8O-fv04sL_GswKYaAZhh-KaB6l0bI96tGFUqCA-IvbkCc91dJaE5sS-kw9JjW-gFrAQjndXTllEpuDMs3ja1CotF_wMJeVThqAimHS1hkX8fCJS2t6lfvDa-MZNy0E1RyCctwD_AXDpy0ooSGWJU4zBdcpsZe7ZK5cgshVk_fqFQVbKa3QMIzY6s93Z_W3n3eWOJYNC1-K8OViOBuxST93M4w_aOCMdxTBffFywJSGnhw12aQFg18LCHyDGb-cVjcEPVNuXmsuJtAdQbDMP9AXbRO9cSTPSsE5RAk.QBC_h8RqywKbVMA3IuhQVQ/__results__.html?sharingControls=true

The difference in scale for input variables does not affect all 
machine learning algorithms. Some of them are sensitive to feature 
scaling while others are not.

- **Gradient Descent Algorithm**

Machine learning algorithms like linear regression, logistic 
regression, neural network, etc. that use gradient descent as an 
optimization technique require data to be scaled.

- **Distance Based-Algorithm**

Distance algorithms like KNN, K-means, and SVM are most affected by 
the range of features. This is because they are using distances between 
data points to determine their similarity.

- **Tree-based algorithms** are more robust to the scale of the features.

Scaling is critical, while performing **Principal Component Analysis(PCA)**.
 PCA tries to get the features with maximum variance and the variance is
 high for high magnitude features. This skews the PCA towards high 
magnitude features.

https://datascience.stackexchange.com/questions/43972/when-should-i-use-standardscaler-and-when-minmaxscaler

> Although normalization via min-max scaling is a commonly used 
technique that is useful when we need values in a bounded interval, 
standardization can be more practical for many machine learning 
algorithms. The reason is that many linear models, such as the logistic 
regression and SVM, [...] initialize the weights to 0 or small random 
values close to 0. Using standardization, we center the feature columns 
at mean 0 with standard deviation 1 so that the feature columns take the
 form of a normal distribution, which makes it easier to learn the 
weights. Furthermore, standardization maintains useful information about
 outliers and makes the algorithm less sensitive to them in contrast to 
min-max scaling, which scales the data to a limited range of values.
> 

https://sebastianraschka.com/Articles/2014_about_feature_scaling.html#standardization-and-min-max-scaling

Gute Visualisierung der Normierungen

https://stackoverflow.com/questions/58664419/is-it-necessary-to-use-standardscaler-on-y-train-and-y-test-if-yes-cases

Quoting from [here](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html):

> Standardization of a dataset is a common requirement for many machine
  learning estimators: they might behave badly if the individual
  features do not more or less look like standard normally distributed
  data (e.g. Gaussian with 0 mean and unit variance).
> 
> 
> For instance many elements used in the objective function of a
>   learning algorithm (such as the RBF kernel of Support Vector Machines
>   or the L1 and L2 regularizers of linear models) assume that all
>   features are centered around 0 and have variance in the same order. If
>   a feature has a variance that is orders of magnitude larger that
>   others, it might dominate the objective function and make the
>   estimator unable to learn from other features correctly as expected.
> 

So probably When your features has different scales/distributions you should standardize/scale their values.

## Trainings vs Testdaten

https://datascience.stackexchange.com/questions/111098/sklearn-standardscaler-use-in-production

There are 2 scenarios:

1. Your training data have entirely different distribution vs. production.

In this case, be cautious - you are having a **sampling bias**.
 This is bad because your model learns from the training data, and would
 not be able to cope with new data. In this case, it is best to rethink 
your problem and data collection process.

1. You expect data distribution in production to divert gradually from training data.

This is a common issue called **data drift**. One solution is to monitor the change in distribution, and re-train the model with new incoming data where necessary.

Finally, if for whatever reason you really want to hard-code a mean and std in, you may use the [set_params](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler.set_params) method call, or do the subtraction and division manually.

## Datadrift

https://datascience.stackexchange.com/questions/111098/sklearn-standardscaler-use-in-production

How can I deploy a StandardScaler in production by initializing it with previous settings when the original data is not available or it is not practical to use the original data ?

## Aufgaben

### Task 1

https://www.dropbox.com/scl/fi/2qgbmhaz1lnwwl7tfkesn/second_Preprocessing_Wiederholung_und_Anwendung_Frauke.py?rlkey=jgj7nzgwddmcemjgxpcgdqjr6&dl=0

### Task 2

https://www.dropbox.com/scl/fi/guj48kcqenlhtycecsygs/main_preprocessing_encoding_scaling_chrissee.py?rlkey=7m958s9ijegcfabh1u0pqavhu&dl=0

Lösung: 

https://www.dropbox.com/scl/fi/guj48kcqenlhtycecsygs/main_preprocessing_encoding_scaling_chrissee.py?rlkey=7m958s9ijegcfabh1u0pqavhu&dl=0

### Task 3

https://www.dropbox.com/scl/fi/0kgubrc21unbyy33arqts/Tag2_preprocessing_Milos.py?rlkey=vgw52cjcbyre9abqczjv8hbdc&dl=0