# Tag 5 PCA, Dimensionsreduktion

## Datenvorbereitung

Daten sollten standartisiert werden. Ziel: Die Dimensionen sollen gleichen Einfluss haben und die Datenpunkte, bzw. die Werte aus unterschiedlichen Dimensionen sollen gleich gewichtet sein.

### Unterschied PCA, lineare Regression

https://stats.stackexchange.com/questions/2691/making-sense-of-principal-component-analysis-eigenvectors-eigenvalues

If you were to regress x ~ y (as opposed to y ~ x in the first example) it would minimize error like this:

![](https://i.sstatic.net/pHbub.png)

and PCA effectively minimizes error orthogonal to the model itself, like so:

![](https://i.sstatic.net/bOl5N.png)