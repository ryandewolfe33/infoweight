##############
 How It Works
##############

The information weight transform is a method for reweighting a count
matrix (for example, a bag-of-words matrix) that increases the
importance of the interesting/informative columns. For historical
reasons, we'll described the information weight transform on a
bag-of-words matrix, but the method is applicable to any count matrix.

************
 Derivation
************

We start with a set of documents :math:`D` which contain words
:math:`W`, and we construct the bag-of-words matrix :math:`C` where the
entry :math:`C_{d,w}` is the number of times word :math:`w` occurs in
document :math:`d`. Dividing :math:`C` by the total number of words
gives a joint probability distribuiton :math:`P_{D,W}` over the words
and documents.

Suppose we sampled the joint distribution :math:`P_{D,W}`. The
probability of getting a document :math:`d` is proportional to the
number of words in :math:`d`, and is exactly the marginal distribution
:math:`P_D`. Suppose now that we looked at which word :math:`w` was
sampled. The probability of getting each document would now be
proportional to the number of times :math:`w` occurs, and is exactly the
conditional distribution :math:`P_{D|w}`. We can quantify the amount of
information that observing the word :math:`w` provided by calculating
the decrease in uncertainity about which document was sampled when
moving from :math:`P_D` to :math:`P_{D|w}`. The decrease in uncertainity
(or gain in information), which we call the information weight of column
:math:`w`, is given by the KL-Divergence and is computed as

.. math::

   D_{KL}(P_{D|w} || P_D) = \sum_{d \in D} P_{D|w}(d) \log \left( \frac{ P_{D|w}(d) }
   { P_D(d) } \right).

The information weight measures how much a columns distribution deviates
from the marginal distribution and is measured in bit (assuming the log
is base 2), and is our measure of how interesting/informative a column
is. The information weight transform simply multiplies each column in
the joint distribution by its information weight.

*********
 Example
*********

Let's look at an example. Taking data derived from the `What's Cooking?`
Kaggle competition [1]_, we constructed a count matrix of cuisines and
ingredients. The rows represent cuisines and each columns represents one
ingredient, and the entry counts the number of recipies in the dataset
of the cuisine that contain the ingredient.

In the image below, we plot the marginal distribution and the
conditional distributions of `Salt` and `Sake`. Assuming the number of
ingredients in each recipie is similar (in this dataset it is), the
marginal distribution is approximately proprotional to the number of
recipeies in each cuisine; i.e. the italian bar is larger than the
japanese bar because there are more italian recipes than japanese
recipes in the dataset. Looking at the conditional distribtion of salt,
we see it's quite similar to the marginal distribution; this is not
surpirsing since most recipes use salt. Since the distributions are
similar, salt will have a low information weight. In contrast, the
conditional distribution of sake is very different from the marginal, so
if we knew the recipe contained sake there would be less uncertainity
about which cuisine it came from. This means Sake will have a large
information weight (relative to salt). Indeed, the information weight of
sake is :math:`0.275` compared to :math:`0.003` for salt.

.. image:: images/ingredient_distributions.png

**********************
 Connection to TF-IDF
**********************

The information weight transform is closely related to TF-IDF [2]_,
which has been the default reweighting method since it's creation.
However, despite its success for reweigting vector representations, it
is only justified by a heuristic, and

The TF-IDF transform replaces each value in the count matrix with the
product of the term frequency (TF) and inverse documnet frequency (IDF).
The term frequency is exactly the probability from the joint
distribution :math:`P_{D,W}`, and the inverse document frequency is
typically written as :math:`\log \left( \frac{ |D| }{ n_w } \right)`,
where :math:`|D|` is the number of documents and :math:`n_w` is the
number of documents containing word :math:`w`. If we concecptually start
from the joint distribution instead of the count matrix, then TF-IDF
multiplies each column in the joint distribution by its inverse document
frequency, which makes it clear the the information weight transform is
only replacing the inverse docuemnt frequency by the information weight.

Under the following conditions, the information weight is equal to the
inverse document frequency, and so the information weight transform is
equal to TF-IDF; the conditions can be thought of as the particular
heuristic of TF-IDF [3]_.

#. Each document has the same length

#. If a word :math:`w` appears in a document, it does so a constant
   number of times; this constanst :math:`c_w` may be different for
   different words

Under assumption (1), :math:`P_D(d) = 1/|D|`. Under assumption (2),

.. math::

   P_{D|w}(d) = \begin{cases}
   1 / n_w & w \in d \\
   0 & w \not \in d. \\
   \end{cases}

So in the KL divergence computation we only need to sum over documents
that contain :math:`w`, so the log term is constant and :math:`\sum_{d
\in D | w \in d} 1 / n_w = 1`. Thus,

.. math::

   D_{KL}(P_{D|w} || P_D) &= \sum_{d \in D} P_{D|w}(d) \log \left( \frac{ P_{D|w}(d) }
   { P_D(d) } \right) \\
   &= \sum_{d \in D | w \in d} \frac{ 1 }{ n_w } \log \left( \frac{ 1 / n_w }{ 1 / |D| } \right) \\
   &= \log \left( \frac{ |D|} { n_w } \right).

In this sense, you can think of the Information Weight Transform as a
TF-IDF which accounts for variability in document lengths and the
information provided by the relative frequency of a word in different
documents.

************
 References
************

.. [1]

   Wendy Kan. What's Cooking?.
   https://www.kaggle.com/competitions/whats-cooking, 2015. Kaggle.

.. [2]

   Karen Sparck Jones. A STATISTICAL INTERPRETATION OF TERM SPECIFICITY AND
   ITS APPLICATION IN RETRIEVAL. Journal of Documentation 28(1):11-21,
   1972. `doi: 10.1108/eb026526 <https://doi.org/10.1108/eb026526>`__

.. [3]

   Akiko Aizawa. An information-theoretic perspective of tf-idf measures.
   Information Processing & Management 39(1):45-65, 2003. `doi:
   10.1016/S0306-4573(02)00021-3
   <https://doi.org/10.1016/S0306-4573(02)00021-3>`__
