#-----------------------------------------------------------------------------------------------
#          m y _ u t i l s . p y -- Utilities for the LexicalVectorizer in Sentiment_Analysis.py
#-----------------------------------------------------------------------------------------------
# PURPOSE
# Serves as the utilities for the _sentiment_extractor object in the LexicialVectorizer in
# Sentiment_Analysis.py
#
# AUTHOR
# Registration Number: 1506441
# This code contains some information from Richert and Coelho (2013), the use of
# the LexicalVectorizer and the utilities for my_utils.py for SentiWordNet is an adapted
# version of their code.
# Other than the aformentioned adaptation I hereby certify that this program
# is entirely my work.
#----------------------------------------------------------------------------------------------


import os
import sys
import collections
import csv
import json
import numpy as np


data_src = "data"

if not os.path.exists(data_src):
    raise RuntimeError("Data directory not found")


def sentiword():

    sent_scores = collections.defaultdict(list)
    sentiwordnet_path = os.path.join(data_src, "SentiWordNet_3.0.0_20130122.txt")

    if not os.path.exists(sentiwordnet_path):
        print("Download Sentiword")
        sys.exit(1)

    with open(sentiwordnet_path, 'r') as csvfile:
        reader = csv.reader(csvfile, delimiter='\t', quotechar='"')
        for line in reader:
            if line[0].startswith("#"):
                continue
            if len(line) == 1:
                continue

            POS, ID, PosScore, NegScore, SynsetTerms, Gloss = line
            if len(POS) == 0 or len(ID) == 0:
                continue
            
            for term in SynsetTerms.split(" "):
                term = term.split("#")[0]
                term = term.replace("-", " ").replace("_", " ")
                key = "%s/%s" % (POS, term.split("#")[0])
                sent_scores[key].append((float(PosScore), float(NegScore)))
    for key, value in sent_scores.items():
        sent_scores[key] = np.mean(value, axis=0)

    return sent_scores
