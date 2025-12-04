#------------------------------------------------------------------------------------------
# S e n t i m e n t _ A n a l y s i s . p y -- Pre-processing and Sentiment Classification
#------------------------------------------------------------------------------------------
# PURPOSE
# This program takes in an input of TripAdvisor reviews from the following website
# http://times.cs.uiuc.edu/~wang296/Data/ extracted by Wang et al. (2010,2011).
# The task here is to build a classifier that can perform to a high accuracy
# sentiment classification into either positive and negative reviews.
#
# USAGE
#
# The use of lexical-based approaches (using SentiWordNet) in this case called
# the LexicalVectorizer and also the use of the TfidfVectorizer supplied by
# scikit-learn will be used in combination to create a final transformer that
# when combined with a classifier returns a high performing system.
#
#
# RESULTS
#
# The highest results achieved here was an F1-score of 96.15% for sentiment
# classification of reviews when the LexicalVectorizer is combined with the
# TfidfVectorizer with the use of the optimal word types and parameters respectively
#
# AUTHOR
# Registration Number: 1506441
# This code contains some information from Richert and Coelho (2013), the use of
# the LexicalVectorizer and the utilities for SentiWordNet in my_utils.py is
# an adaptedversion of their code.
# Other than the aformentioned adaptation I hereby certify that this program
# is entirely my work.
#------------------------------------------------------------------------------------------

import sys
import math
import nltk
from nltk.tokenize import word_tokenize 
import io
import math
import json
import csv
import re
import warnings
import pandas as pd
from langdetect import detect
import os
import nltk
import numpy as np
from sklearn.cross_validation import ShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from my_utils import sentiword 
from pandas import DataFrame
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import BernoulliNB
from sklearn import svm
from sklearn import linear_model
from pandas import DataFrame
from sklearn import metrics
from sklearn import linear_model




# The list of hotel files this extract from, this should be in the same directory
# as Sentiment_Analysis.py


hotel = ['hotel_100504_parsed.txt',
'hotel_100505_parsed.txt',
'hotel_100506_parsed.txt',
'hotel_100507_parsed.txt',
'hotel_100509_parsed.txt',
'hotel_100527_parsed.txt',
'hotel_100537_parsed.txt',
'hotel_100540_parsed.txt',
'hotel_100542_parsed.txt',
'hotel_100544_parsed.txt',
'hotel_100547_parsed.txt',
'hotel_100554_parsed.txt',
'hotel_100560_parsed.txt',
'hotel_100561_parsed.txt',
'hotel_100562_parsed.txt',
'hotel_100564_parsed.txt',
'hotel_100565_parsed.txt',
'hotel_100567_parsed.txt',
'hotel_100569_parsed.txt',
'hotel_100570_parsed.txt',
'hotel_100574_parsed.txt',
'hotel_100577_parsed.txt',
'hotel_100581_parsed.txt',
'hotel_100584_parsed.txt',
'hotel_100585_parsed.txt',
'hotel_100586_parsed.txt',
'hotel_100587_parsed.txt',
'hotel_100589_parsed.txt',
'hotel_100597_parsed.txt',
'hotel_100602_parsed.txt',
'hotel_100603_parsed.txt',
'hotel_100605_parsed.txt',
'hotel_1006063_parsed.txt',
'hotel_100610_parsed.txt',
'hotel_100617_parsed.txt',
'hotel_100619_parsed.txt',
'hotel_1049387_parsed.txt',
'hotel_1050848_parsed.txt',
'hotel_1055559_parsed.txt',
'hotel_1068246_parsed.txt',
'hotel_1071829_parsed.txt',
'hotel_1083206_parsed.txt',
'hotel_1084661_parsed.txt',
'hotel_109367_parsed.txt',
'hotel_109379_parsed.txt',
'hotel_109412_parsed.txt',
'hotel_109413_parsed.txt',
'hotel_109426_parsed.txt',
'hotel_109452_parsed.txt',
'hotel_109454_parsed.txt',
'hotel_109571_parsed.txt',
'hotel_1095744_parsed.txt',
'hotel_111418_parsed.txt',
'hotel_111422_parsed.txt',
'hotel_111423_parsed.txt',
'hotel_111444_parsed.txt',
'hotel_111530_parsed.txt',
'hotel_111751_parsed.txt',
'hotel_111892_parsed.txt',
'hotel_1119270_parsed.txt',
'hotel_111969_parsed.txt',
'hotel_111974_parsed.txt',
'hotel_111978_parsed.txt',
'hotel_111983_parsed.txt',
'hotel_111993_parsed.txt',
'hotel_112000_parsed.txt',
'hotel_112007_parsed.txt',
'hotel_112154_parsed.txt',
'hotel_112162_parsed.txt',
'hotel_112179_parsed.txt',
'hotel_112293_parsed.txt',
'hotel_112303_parsed.txt',
'hotel_112304_parsed.txt',
'hotel_112307_parsed.txt',
'hotel_112325_parsed.txt',
'hotel_112328_parsed.txt',
'hotel_112335_parsed.txt',
'hotel_112347_parsed.txt',
'hotel_112360_parsed.txt',
'hotel_112373_parsed.txt',
'hotel_112412_parsed.txt',
'hotel_1126079_parsed.txt',
'hotel_1127236_parsed.txt',
'hotel_113300_parsed.txt',
'hotel_113317_parsed.txt',
'hotel_113923_parsed.txt',
'hotel_113924_parsed.txt',
'hotel_113927_parsed.txt',
'hotel_113928_parsed.txt',
'hotel_113940_parsed.txt',
'hotel_114008_parsed.txt',
'hotel_114024_parsed.txt',
'hotel_114026_parsed.txt',
'hotel_114027_parsed.txt',
'hotel_114031_parsed.txt',
'hotel_114032_parsed.txt',
'hotel_114134_parsed.txt',
'hotel_114149_parsed.txt',
'hotel_114150_parsed.txt',
'hotel_114942_parsed.txt',
'hotel_115244_parsed.txt',
'hotel_115248_parsed.txt',
'hotel_115251_parsed.txt',
'hotel_115265_parsed.txt',
'hotel_115482_parsed.txt',
'hotel_115484_parsed.txt',
'hotel_115623_parsed.txt',
'hotel_115625_parsed.txt',
'hotel_115644_parsed.txt',
'hotel_115754_parsed.txt',
'hotel_115755_parsed.txt',
'hotel_1159023_parsed.txt',
'hotel_1159881_parsed.txt',
'hotel_116270_parsed.txt',
'hotel_1163894_parsed.txt',
'hotel_1166502_parsed.txt',
'hotel_1191442_parsed.txt',
'hotel_119355_parsed.txt',
'hotel_119382_parsed.txt',
'hotel_119593_parsed.txt',
'hotel_119601_parsed.txt',
'hotel_119623_parsed.txt',
'hotel_119625_parsed.txt',
'hotel_119637_parsed.txt',
'hotel_119643_parsed.txt',
'hotel_119650_parsed.txt',
'hotel_119657_parsed.txt',
'hotel_119658_parsed.txt',
'hotel_119661_parsed.txt',
'hotel_119665_parsed.txt',
'hotel_120330_parsed.txt',
'hotel_120376_parsed.txt',
'hotel_120380_parsed.txt',
'hotel_120432_parsed.txt',
'hotel_120684_parsed.txt',
'hotel_120756_parsed.txt',
'hotel_120821_parsed.txt',
'hotel_120822_parsed.txt',
'hotel_120831_parsed.txt',
'hotel_120848_parsed.txt',
'hotel_120852_parsed.txt',
'hotel_120861_parsed.txt',
'hotel_120977_parsed.txt',
'hotel_120988_parsed.txt',
'hotel_122020_parsed.txt',
'hotel_1225375_parsed.txt',
'hotel_122703_parsed.txt',
'hotel_122715_parsed.txt',
'hotel_122998_parsed.txt',
'hotel_123003_parsed.txt',
'hotel_123004_parsed.txt',
'hotel_123016_parsed.txt',
'hotel_123021_parsed.txt',
'hotel_123022_parsed.txt',
'hotel_123036_parsed.txt',
'hotel_123039_parsed.txt',
'hotel_123519_parsed.txt',
'hotel_123524_parsed.txt',
'hotel_124044_parsed.txt',
'hotel_124048_parsed.txt',
'hotel_124176_parsed.txt',
'hotel_124264_parsed.txt',
'hotel_124270_parsed.txt',
'hotel_124765_parsed.txt',
'hotel_125161_parsed.txt',
'hotel_126260_parsed.txt',
'hotel_126402_parsed.txt',
'hotel_141997_parsed.txt',
'hotel_142261_parsed.txt',
'hotel_145477_parsed.txt',
'hotel_146826_parsed.txt',
'hotel_147790_parsed.txt',
'hotel_148042_parsed.txt',
'hotel_148043_parsed.txt',
'hotel_148045_parsed.txt',
'hotel_148560_parsed.txt',
'hotel_148598_parsed.txt',
'hotel_148789_parsed.txt',
'hotel_148807_parsed.txt',
'hotel_149213_parsed.txt',
'hotel_149214_parsed.txt',
'hotel_149397_parsed.txt',
'hotel_149399_parsed.txt',
'hotel_149864_parsed.txt',
'hotel_149920_parsed.txt',
'hotel_149921_parsed.txt',
'hotel_150241_parsed.txt',
'hotel_150443_parsed.txt',
'hotel_150444_parsed.txt',
'hotel_150446_parsed.txt',
'hotel_150496_parsed.txt',
'hotel_150841_parsed.txt',
'hotel_150842_parsed.txt',
'hotel_150849_parsed.txt',
'hotel_150854_parsed.txt',
'hotel_150855_parsed.txt',
'hotel_151022_parsed.txt',
'hotel_151671_parsed.txt',
'hotel_151679_parsed.txt',
'hotel_151713_parsed.txt',
'hotel_151806_parsed.txt',
'hotel_151815_parsed.txt',
'hotel_151823_parsed.txt',
'hotel_151827_parsed.txt',
'hotel_151832_parsed.txt',
'hotel_151941_parsed.txt',
'hotel_151961_parsed.txt',
'hotel_152463_parsed.txt',
'hotel_152467_parsed.txt',
'hotel_152468_parsed.txt',
'hotel_152469_parsed.txt',
'hotel_152473_parsed.txt',
'hotel_152474_parsed.txt',
'hotel_153716_parsed.txt',
'hotel_153936_parsed.txt',
'hotel_153938_parsed.txt',
'hotel_154638_parsed.txt',
'hotel_154659_parsed.txt',
'hotel_154668_parsed.txt',
'hotel_155796_parsed.txt',
'hotel_155800_parsed.txt',
'hotel_156086_parsed.txt',
'hotel_156507_parsed.txt',
'hotel_156511_parsed.txt',
'hotel_169786_parsed.txt',
'hotel_169795_parsed.txt',
'hotel_183057_parsed.txt',
'hotel_183092_parsed.txt',
'hotel_185401_parsed.txt',
'hotel_185406_parsed.txt',
'hotel_187737_parsed.txt',
'hotel_188729_parsed.txt',
'hotel_188732_parsed.txt',
'hotel_188743_parsed.txt',
'hotel_188746_parsed.txt',
'hotel_188937_parsed.txt',
'hotel_188961_parsed.txt',
'hotel_188975_parsed.txt',
'hotel_189227_parsed.txt',
'hotel_189387_parsed.txt',
'hotel_189389_parsed.txt',
'hotel_189397_parsed.txt',
'hotel_189699_parsed.txt',
'hotel_189799_parsed.txt',
'hotel_190149_parsed.txt',
'hotel_190158_parsed.txt',
'hotel_190556_parsed.txt',
'hotel_190569_parsed.txt',
'hotel_190599_parsed.txt',
'hotel_190614_parsed.txt',
'hotel_190615_parsed.txt',
'hotel_190616_parsed.txt',
'hotel_190617_parsed.txt',
'hotel_190635_parsed.txt',
'hotel_190664_parsed.txt',
'hotel_190667_parsed.txt',
'hotel_190694_parsed.txt',
'hotel_190823_parsed.txt',
'hotel_191046_parsed.txt',
'hotel_191158_parsed.txt',
'hotel_191159_parsed.txt',
'hotel_191164_parsed.txt',
'hotel_191437_parsed.txt',
'hotel_191438_parsed.txt',
'hotel_192044_parsed.txt',
'hotel_192064_parsed.txt',
'hotel_192090_parsed.txt',
'hotel_193121_parsed.txt',
'hotel_194233_parsed.txt',
'hotel_194278_parsed.txt',
'hotel_194308_parsed.txt',
'hotel_194317_parsed.txt',
'hotel_195006_parsed.txt',
'hotel_195007_parsed.txt',
'hotel_195128_parsed.txt',
'hotel_195402_parsed.txt',
'hotel_195406_parsed.txt',
'hotel_195432_parsed.txt',
'hotel_195703_parsed.txt',
'hotel_195705_parsed.txt',
'hotel_195793_parsed.txt',
'hotel_195855_parsed.txt',
'hotel_195943_parsed.txt',
'hotel_196103_parsed.txt',
'hotel_197428_parsed.txt',
'hotel_197447_parsed.txt',
'hotel_197458_parsed.txt',
'hotel_197468_parsed.txt',
'hotel_197530_parsed.txt',
'hotel_197534_parsed.txt',
'hotel_197636_parsed.txt',
'hotel_197666_parsed.txt',
'hotel_197790_parsed.txt',
'hotel_197792_parsed.txt',
'hotel_197794_parsed.txt',
'hotel_198051_parsed.txt',
'hotel_198085_parsed.txt',
'hotel_198099_parsed.txt',
'hotel_198109_parsed.txt',
'hotel_198674_parsed.txt',
'hotel_198701_parsed.txt',
'hotel_199309_parsed.txt',
'hotel_199310_parsed.txt',
'hotel_199311_parsed.txt',
'hotel_199313_parsed.txt',
'hotel_199319_parsed.txt',
'hotel_199321_parsed.txt',
'hotel_199348_parsed.txt',
'hotel_199349_parsed.txt',
'hotel_199355_parsed.txt',
'hotel_199360_parsed.txt',
'hotel_199363_parsed.txt',
'hotel_199365_parsed.txt',
'hotel_199376_parsed.txt',
'hotel_199395_parsed.txt',
'hotel_199397_parsed.txt',
'hotel_199404_parsed.txt',
'hotel_199420_parsed.txt',
'hotel_199430_parsed.txt',
'hotel_200257_parsed.txt',
'hotel_200263_parsed.txt',
'hotel_200345_parsed.txt',
'hotel_200437_parsed.txt',
'hotel_200444_parsed.txt',
'hotel_200948_parsed.txt',
'hotel_202272_parsed.txt',
'hotel_202274_parsed.txt',
'hotel_202278_parsed.txt',
'hotel_202279_parsed.txt',
'hotel_202450_parsed.txt',
'hotel_202459_parsed.txt',
'hotel_202460_parsed.txt',
'hotel_202654_parsed.txt',
'hotel_202962_parsed.txt',
'hotel_202968_parsed.txt',
'hotel_202971_parsed.txt',
'hotel_202972_parsed.txt',
'hotel_202973_parsed.txt',
'hotel_202976_parsed.txt',
'hotel_202977_parsed.txt',
'hotel_202982_parsed.txt',
'hotel_202984_parsed.txt',
'hotel_202988_parsed.txt',
'hotel_202990_parsed.txt',
'hotel_202991_parsed.txt',
'hotel_202993_parsed.txt',
'hotel_202994_parsed.txt',
'hotel_203000_parsed.txt',
'hotel_203005_parsed.txt',
'hotel_203869_parsed.txt',
'hotel_203902_parsed.txt',
'hotel_203905_parsed.txt',
'hotel_203921_parsed.txt',
'hotel_203929_parsed.txt',
'hotel_203948_parsed.txt',
'hotel_203957_parsed.txt',
'hotel_203970_parsed.txt',
'hotel_205771_parsed.txt',
'hotel_205774_parsed.txt',
'hotel_206846_parsed.txt',
'hotel_206921_parsed.txt',
'hotel_206928_parsed.txt',
'hotel_206933_parsed.txt',
'hotel_206936_parsed.txt',
'hotel_206937_parsed.txt',
'hotel_206988_parsed.txt',
'hotel_206992_parsed.txt',
'hotel_207838_parsed.txt',
'hotel_208082_parsed.txt',
'hotel_208096_parsed.txt',
'hotel_208209_parsed.txt',
'hotel_208210_parsed.txt',
'hotel_208453_parsed.txt',
'hotel_208454_parsed.txt',
'hotel_208587_parsed.txt',
'hotel_208591_parsed.txt',
'hotel_208594_parsed.txt',
'hotel_208596_parsed.txt',
'hotel_209356_parsed.txt',
'hotel_209382_parsed.txt',
'hotel_209422_parsed.txt',
'hotel_209424_parsed.txt',
'hotel_209583_parsed.txt',
'hotel_209618_parsed.txt',
'hotel_209621_parsed.txt',
'hotel_214170_parsed.txt',
'hotel_214675_parsed.txt',
'hotel_214680_parsed.txt',
'hotel_214683_parsed.txt',
'hotel_214688_parsed.txt',
'hotel_217000_parsed.txt',
'hotel_217148_parsed.txt',
'hotel_217193_parsed.txt',
'hotel_217378_parsed.txt',
'hotel_217386_parsed.txt',
'hotel_217397_parsed.txt',
'hotel_217486_parsed.txt',
'hotel_217522_parsed.txt',
'hotel_217546_parsed.txt',
'hotel_217616_parsed.txt',
'hotel_217626_parsed.txt',
'hotel_217630_parsed.txt',
'hotel_217704_parsed.txt',
'hotel_217715_parsed.txt',
'hotel_217721_parsed.txt',
'hotel_217795_parsed.txt',
'hotel_217798_parsed.txt',
'hotel_217803_parsed.txt',
'hotel_217807_parsed.txt',
'hotel_217813_parsed.txt',
'hotel_217844_parsed.txt',
'hotel_217904_parsed.txt',
'hotel_218100_parsed.txt',
'hotel_218479_parsed.txt',
'hotel_218480_parsed.txt',
'hotel_218482_parsed.txt',
'hotel_218483_parsed.txt',
'hotel_218486_parsed.txt',
'hotel_218492_parsed.txt',
'hotel_218523_parsed.txt',
'hotel_218524_parsed.txt',
'hotel_218544_parsed.txt',
'hotel_218776_parsed.txt',
'hotel_219144_parsed.txt',
'hotel_219292_parsed.txt',
'hotel_219988_parsed.txt',
'hotel_222912_parsed.txt',
'hotel_222957_parsed.txt',
'hotel_222958_parsed.txt',
'hotel_222959_parsed.txt',
'hotel_222984_parsed.txt',
'hotel_222985_parsed.txt',
'hotel_223040_parsed.txt',
'hotel_223041_parsed.txt',
'hotel_223046_parsed.txt',
'hotel_223053_parsed.txt',
'hotel_223116_parsed.txt',
'hotel_223120_parsed.txt',
'hotel_223121_parsed.txt',
'hotel_223122_parsed.txt',
'hotel_223128_parsed.txt',
'hotel_223129_parsed.txt',
'hotel_223130_parsed.txt',
'hotel_223133_parsed.txt',
'hotel_223217_parsed.txt',
'hotel_223218_parsed.txt',
'hotel_223219_parsed.txt',
'hotel_223408_parsed.txt',
'hotel_223860_parsed.txt',
'hotel_223938_parsed.txt',
'hotel_223955_parsed.txt',
'hotel_223971_parsed.txt',
'hotel_224130_parsed.txt',
'hotel_224168_parsed.txt',
'hotel_224194_parsed.txt',
'hotel_224196_parsed.txt',
'hotel_224214_parsed.txt',
'hotel_224221_parsed.txt',
'hotel_224224_parsed.txt',
'hotel_224241_parsed.txt',
'hotel_224248_parsed.txt',
'hotel_224250_parsed.txt',
'hotel_224616_parsed.txt',
'hotel_224783_parsed.txt',
'hotel_224835_parsed.txt',
'hotel_224843_parsed.txt',
'hotel_224856_parsed.txt',
'hotel_224866_parsed.txt',
'hotel_224875_parsed.txt',
'hotel_224877_parsed.txt',
'hotel_224948_parsed.txt',
'hotel_224951_parsed.txt',
'hotel_224953_parsed.txt',
'hotel_224955_parsed.txt',
'hotel_224956_parsed.txt',
'hotel_224957_parsed.txt',
'hotel_225459_parsed.txt',
'hotel_225873_parsed.txt',
'hotel_226187_parsed.txt',
'hotel_226834_parsed.txt',
'hotel_227459_parsed.txt',
'hotel_227463_parsed.txt',
'hotel_227464_parsed.txt',
'hotel_227465_parsed.txt',
'hotel_227765_parsed.txt',
'hotel_228329_parsed.txt',
'hotel_228375_parsed.txt',
'hotel_228377_parsed.txt',
'hotel_228395_parsed.txt',
'hotel_228419_parsed.txt',
'hotel_228464_parsed.txt',
'hotel_228465_parsed.txt',
'hotel_228466_parsed.txt',
'hotel_228467_parsed.txt',
'hotel_228479_parsed.txt',
'hotel_228483_parsed.txt',
'hotel_228500_parsed.txt',
'hotel_228507_parsed.txt',
'hotel_228512_parsed.txt',
'hotel_228527_parsed.txt',
'hotel_228531_parsed.txt',
'hotel_228544_parsed.txt',
'hotel_228556_parsed.txt',
'hotel_228563_parsed.txt',
'hotel_228573_parsed.txt',
'hotel_228592_parsed.txt',
'hotel_228600_parsed.txt',
'hotel_228607_parsed.txt',
'hotel_228610_parsed.txt',
'hotel_228617_parsed.txt',
'hotel_228621_parsed.txt',
'hotel_228626_parsed.txt',
'hotel_228634_parsed.txt',
'hotel_228636_parsed.txt',
'hotel_228642_parsed.txt',
'hotel_228648_parsed.txt',
'hotel_228653_parsed.txt',
'hotel_228663_parsed.txt',
'hotel_228696_parsed.txt',
'hotel_228728_parsed.txt',
'hotel_228739_parsed.txt',
'hotel_228759_parsed.txt',
'hotel_228809_parsed.txt',
'hotel_229002_parsed.txt',
'hotel_229017_parsed.txt',
'hotel_229021_parsed.txt',
'hotel_229032_parsed.txt',
'hotel_229063_parsed.txt',
'hotel_229073_parsed.txt',
'hotel_229123_parsed.txt',
'hotel_229124_parsed.txt',
'hotel_229137_parsed.txt',
'hotel_229144_parsed.txt',
'hotel_229149_parsed.txt',
'hotel_229151_parsed.txt',
'hotel_229156_parsed.txt',
'hotel_229160_parsed.txt',
'hotel_229164_parsed.txt',
'hotel_229171_parsed.txt',
'hotel_229182_parsed.txt',
'hotel_229203_parsed.txt',
'hotel_229211_parsed.txt',
'hotel_229228_parsed.txt',
'hotel_229237_parsed.txt',
'hotel_229477_parsed.txt',
'hotel_229478_parsed.txt',
'hotel_229480_parsed.txt',
'hotel_229495_parsed.txt',
'hotel_229497_parsed.txt',
'hotel_229602_parsed.txt',
'hotel_229621_parsed.txt',
'hotel_229676_parsed.txt',
'hotel_229677_parsed.txt',
'hotel_229678_parsed.txt',
'hotel_229679_parsed.txt',
'hotel_229681_parsed.txt',
'hotel_229872_parsed.txt',
'hotel_229875_parsed.txt',
'hotel_230103_parsed.txt',
'hotel_230104_parsed.txt',
'hotel_230112_parsed.txt',
'hotel_230114_parsed.txt',
'hotel_230117_parsed.txt',
'hotel_230118_parsed.txt',
'hotel_230119_parsed.txt',
'hotel_230120_parsed.txt',
'hotel_230121_parsed.txt',
'hotel_230122_parsed.txt',
'hotel_230123_parsed.txt',
'hotel_230124_parsed.txt',
'hotel_230125_parsed.txt',
'hotel_230347_parsed.txt',
'hotel_230367_parsed.txt',
'hotel_230372_parsed.txt',
'hotel_230460_parsed.txt',
'hotel_230491_parsed.txt',
'hotel_230550_parsed.txt',
'hotel_230572_parsed.txt',
'hotel_230574_parsed.txt',
'hotel_230616_parsed.txt',
'hotel_230643_parsed.txt',
'hotel_230717_parsed.txt',
'hotel_230719_parsed.txt',
'hotel_230723_parsed.txt',
'hotel_230777_parsed.txt',
'hotel_230832_parsed.txt',
'hotel_230871_parsed.txt',
'hotel_230872_parsed.txt',
'hotel_230875_parsed.txt',
'hotel_230876_parsed.txt',
'hotel_230877_parsed.txt',
'hotel_230905_parsed.txt',
'hotel_230908_parsed.txt',
'hotel_231258_parsed.txt',
'hotel_231320_parsed.txt',
'hotel_231323_parsed.txt',
'hotel_231324_parsed.txt',
'hotel_231502_parsed.txt',
'hotel_231504_parsed.txt',
'hotel_231505_parsed.txt',
'hotel_231514_parsed.txt',
'hotel_231519_parsed.txt',
'hotel_231520_parsed.txt',
'hotel_231524_parsed.txt',
'hotel_231525_parsed.txt',
'hotel_231526_parsed.txt',
'hotel_231637_parsed.txt',
'hotel_232321_parsed.txt',
'hotel_232325_parsed.txt',
'hotel_232327_parsed.txt',
'hotel_232328_parsed.txt',
'hotel_232400_parsed.txt',
'hotel_232457_parsed.txt',
'hotel_232458_parsed.txt',
'hotel_232459_parsed.txt',
'hotel_232492_parsed.txt',
'hotel_232493_parsed.txt',
'hotel_232500_parsed.txt',
'hotel_232501_parsed.txt',
'hotel_232502_parsed.txt',
'hotel_232504_parsed.txt',
'hotel_232601_parsed.txt',
'hotel_232775_parsed.txt',
'hotel_232777_parsed.txt',
'hotel_232778_parsed.txt',
'hotel_232781_parsed.txt',
'hotel_232782_parsed.txt',
'hotel_232786_parsed.txt',
'hotel_232788_parsed.txt',
'hotel_232819_parsed.txt',
'hotel_232961_parsed.txt',
'hotel_232962_parsed.txt',
'hotel_232964_parsed.txt',
'hotel_232973_parsed.txt',
'hotel_232975_parsed.txt',
'hotel_232976_parsed.txt',
'hotel_232977_parsed.txt',
'hotel_232980_parsed.txt',
'hotel_233394_parsed.txt',
'hotel_233465_parsed.txt',
'hotel_233490_parsed.txt',
'hotel_233491_parsed.txt',
'hotel_233494_parsed.txt',
'hotel_233571_parsed.txt',
'hotel_233585_parsed.txt',
'hotel_233611_parsed.txt',
'hotel_233725_parsed.txt',
'hotel_233743_parsed.txt',
'hotel_233745_parsed.txt',
'hotel_233863_parsed.txt',
'hotel_233865_parsed.txt',
'hotel_233866_parsed.txt',
'hotel_233880_parsed.txt',
'hotel_234000_parsed.txt',
'hotel_234292_parsed.txt',
'hotel_234397_parsed.txt',
'hotel_234569_parsed.txt',
'hotel_234572_parsed.txt',
'hotel_234573_parsed.txt',
'hotel_234574_parsed.txt',
'hotel_234578_parsed.txt',
'hotel_234579_parsed.txt',
'hotel_234633_parsed.txt',
'hotel_234752_parsed.txt',
'hotel_234771_parsed.txt',
'hotel_234849_parsed.txt',
'hotel_234878_parsed.txt',
'hotel_234880_parsed.txt',
'hotel_234910_parsed.txt',
'hotel_235216_parsed.txt',
'hotel_235513_parsed.txt',
'hotel_235567_parsed.txt',
'hotel_235644_parsed.txt',
'hotel_235978_parsed.txt',
'hotel_235981_parsed.txt',
'hotel_235985_parsed.txt',
'hotel_235986_parsed.txt',
'hotel_235990_parsed.txt',
'hotel_235993_parsed.txt',
'hotel_235997_parsed.txt',
'hotel_235998_parsed.txt',
'hotel_236003_parsed.txt',
'hotel_236037_parsed.txt',
'hotel_236040_parsed.txt',
'hotel_236048_parsed.txt',
'hotel_236057_parsed.txt',
'hotel_236065_parsed.txt',
'hotel_236068_parsed.txt',
'hotel_236071_parsed.txt',
'hotel_236078_parsed.txt',
'hotel_236194_parsed.txt',
'hotel_236198_parsed.txt',
'hotel_236350_parsed.txt',
'hotel_236459_parsed.txt',
'hotel_236511_parsed.txt',
'hotel_237153_parsed.txt',
'hotel_237158_parsed.txt',
'hotel_237506_parsed.txt',
'hotel_237511_parsed.txt',
'hotel_237515_parsed.txt',
'hotel_237516_parsed.txt',
'hotel_237521_parsed.txt',
'hotel_237566_parsed.txt',
'hotel_237567_parsed.txt',
'hotel_237568_parsed.txt',
'hotel_237571_parsed.txt',
'hotel_237572_parsed.txt',
'hotel_237573_parsed.txt',
'hotel_237575_parsed.txt',
'hotel_237580_parsed.txt',
'hotel_237581_parsed.txt',
'hotel_237582_parsed.txt',
'hotel_237585_parsed.txt',
'hotel_237586_parsed.txt',
'hotel_238047_parsed.txt',
'hotel_238488_parsed.txt',
'hotel_238525_parsed.txt',
'hotel_238565_parsed.txt',
'hotel_238569_parsed.txt',
'hotel_238575_parsed.txt',
'hotel_238578_parsed.txt',
'hotel_238594_parsed.txt',
'hotel_238722_parsed.txt',
'hotel_239018_parsed.txt',
'hotel_239019_parsed.txt',
'hotel_239021_parsed.txt',
'hotel_239146_parsed.txt',
'hotel_239158_parsed.txt',
'hotel_239253_parsed.txt',
'hotel_239406_parsed.txt',
'hotel_239458_parsed.txt',
'hotel_239541_parsed.txt',
'hotel_239542_parsed.txt',
'hotel_239591_parsed.txt',
'hotel_239680_parsed.txt',
'hotel_239800_parsed.txt',
'hotel_239892_parsed.txt',
'hotel_239895_parsed.txt',
'hotel_239900_parsed.txt',
'hotel_240164_parsed.txt',
'hotel_240682_parsed.txt',
'hotel_240860_parsed.txt',
'hotel_240875_parsed.txt',
'hotel_240893_parsed.txt',
'hotel_241044_parsed.txt',
'hotel_241678_parsed.txt',
'hotel_241746_parsed.txt',
'hotel_242220_parsed.txt',
'hotel_242222_parsed.txt',
'hotel_242226_parsed.txt',
'hotel_242435_parsed.txt',
'hotel_242962_parsed.txt',
'hotel_242975_parsed.txt',
'hotel_242986_parsed.txt',
'hotel_242987_parsed.txt',
'hotel_243535_parsed.txt',
'hotel_248854_parsed.txt',
'hotel_248857_parsed.txt',
'hotel_248931_parsed.txt',
'hotel_248939_parsed.txt',
'hotel_249326_parsed.txt',
'hotel_249328_parsed.txt',
'hotel_249485_parsed.txt',
'hotel_249487_parsed.txt',
'hotel_249488_parsed.txt',
'hotel_249682_parsed.txt',
'hotel_249693_parsed.txt',
'hotel_249712_parsed.txt',
'hotel_250390_parsed.txt',
'hotel_250454_parsed.txt',
'hotel_250458_parsed.txt',
'hotel_250461_parsed.txt',
'hotel_250849_parsed.txt',
'hotel_250851_parsed.txt',
'hotel_251264_parsed.txt',
'hotel_251793_parsed.txt',
'hotel_252106_parsed.txt',
'hotel_252350_parsed.txt',
'hotel_252442_parsed.txt',
'hotel_252969_parsed.txt',
'hotel_253139_parsed.txt',
'hotel_253188_parsed.txt',
'hotel_253364_parsed.txt',
'hotel_253693_parsed.txt',
'hotel_254575_parsed.txt',
'hotel_254605_parsed.txt',
'hotel_254869_parsed.txt',
'hotel_254870_parsed.txt',
'hotel_254876_parsed.txt',
'hotel_255391_parsed.txt',
'hotel_255394_parsed.txt',
'hotel_255396_parsed.txt',
'hotel_255423_parsed.txt',
'hotel_255425_parsed.txt',
'hotel_255650_parsed.txt',
'hotel_255651_parsed.txt',
'hotel_255673_parsed.txt',
'hotel_255674_parsed.txt',
'hotel_255863_parsed.txt',
'hotel_255865_parsed.txt',
'hotel_256318_parsed.txt',
'hotel_256527_parsed.txt',
'hotel_256531_parsed.txt',
'hotel_256540_parsed.txt',
'hotel_256541_parsed.txt',
'hotel_256544_parsed.txt',
'hotel_256563_parsed.txt',
'hotel_256565_parsed.txt',
'hotel_256567_parsed.txt',
'hotel_256582_parsed.txt',
'hotel_256583_parsed.txt',
'hotel_256595_parsed.txt',
'hotel_256596_parsed.txt',
'hotel_256598_parsed.txt',
'hotel_256603_parsed.txt',
'hotel_256605_parsed.txt',
'hotel_256607_parsed.txt',
'hotel_256610_parsed.txt',
'hotel_256618_parsed.txt',
'hotel_256622_parsed.txt',
'hotel_256624_parsed.txt',
'hotel_256627_parsed.txt',
'hotel_256629_parsed.txt',
'hotel_256632_parsed.txt',
'hotel_256637_parsed.txt',
'hotel_256639_parsed.txt',
'hotel_256647_parsed.txt',
'hotel_256649_parsed.txt',
'hotel_256650_parsed.txt',
'hotel_256652_parsed.txt',
'hotel_256653_parsed.txt',
'hotel_256655_parsed.txt',
'hotel_256659_parsed.txt',
'hotel_256661_parsed.txt',
'hotel_256663_parsed.txt',
'hotel_256666_parsed.txt',
'hotel_256733_parsed.txt',
'hotel_256734_parsed.txt',
'hotel_257281_parsed.txt',
'hotel_257287_parsed.txt',
'hotel_257290_parsed.txt',
'hotel_257310_parsed.txt',
'hotel_257312_parsed.txt',
'hotel_257316_parsed.txt',
'hotel_257469_parsed.txt',
'hotel_257797_parsed.txt',
'hotel_257798_parsed.txt',
'hotel_257877_parsed.txt',
'hotel_258375_parsed.txt',
'hotel_258458_parsed.txt',
'hotel_258459_parsed.txt',
'hotel_258626_parsed.txt',
'hotel_258639_parsed.txt',
'hotel_258705_parsed.txt',
'hotel_258755_parsed.txt',
'hotel_258824_parsed.txt',
'hotel_258868_parsed.txt',
'hotel_258882_parsed.txt',
'hotel_259206_parsed.txt',
'hotel_259219_parsed.txt',
'hotel_259330_parsed.txt',
'hotel_259337_parsed.txt',
'hotel_259360_parsed.txt',
'hotel_259397_parsed.txt',
'hotel_259593_parsed.txt',
'hotel_260049_parsed.txt',
'hotel_260058_parsed.txt',
'hotel_260365_parsed.txt',
'hotel_260621_parsed.txt',
'hotel_260822_parsed.txt',
'hotel_260823_parsed.txt',
'hotel_261070_parsed.txt',
'hotel_262330_parsed.txt',
'hotel_262382_parsed.txt',
'hotel_262569_parsed.txt',
'hotel_263605_parsed.txt',
'hotel_263673_parsed.txt',
'hotel_264232_parsed.txt',
'hotel_264386_parsed.txt',
'hotel_264605_parsed.txt',
'hotel_264705_parsed.txt',
'hotel_265071_parsed.txt',
'hotel_265072_parsed.txt',
'hotel_265073_parsed.txt',
'hotel_265343_parsed.txt',
'hotel_265476_parsed.txt',
'hotel_265628_parsed.txt',
'hotel_265745_parsed.txt',
'hotel_266131_parsed.txt',
'hotel_266322_parsed.txt',
'hotel_266529_parsed.txt',
'hotel_266625_parsed.txt',
'hotel_266802_parsed.txt',
'hotel_266810_parsed.txt',
'hotel_268206_parsed.txt',
'hotel_268207_parsed.txt',
'hotel_268228_parsed.txt',
'hotel_268240_parsed.txt',
'hotel_268249_parsed.txt',
'hotel_268257_parsed.txt',
'hotel_268429_parsed.txt',
'hotel_268430_parsed.txt',
'hotel_268507_parsed.txt',
'hotel_268533_parsed.txt',
'hotel_268641_parsed.txt',
'hotel_269171_parsed.txt',
'hotel_269682_parsed.txt',
'hotel_269966_parsed.txt',
'hotel_270870_parsed.txt',
'hotel_271801_parsed.txt',
'hotel_271939_parsed.txt',
'hotel_272542_parsed.txt',
'hotel_272668_parsed.txt',
'hotel_273175_parsed.txt',
'hotel_273177_parsed.txt',
'hotel_273185_parsed.txt',
'hotel_273503_parsed.txt',
'hotel_273504_parsed.txt',
'hotel_274118_parsed.txt',
'hotel_275097_parsed.txt',
'hotel_275098_parsed.txt',
'hotel_275180_parsed.txt',
'hotel_275251_parsed.txt',
'hotel_275261_parsed.txt',
'hotel_275401_parsed.txt',
'hotel_275403_parsed.txt',
'hotel_275405_parsed.txt',
'hotel_275406_parsed.txt',
'hotel_275581_parsed.txt',
'hotel_275799_parsed.txt',
'hotel_275837_parsed.txt',
'hotel_275840_parsed.txt',
'hotel_275841_parsed.txt',
'hotel_275844_parsed.txt',
'hotel_275848_parsed.txt',
'hotel_275856_parsed.txt',
'hotel_275858_parsed.txt',
'hotel_276043_parsed.txt',
'hotel_276421_parsed.txt',
'hotel_276938_parsed.txt',
'hotel_277273_parsed.txt',
'hotel_277657_parsed.txt',
'hotel_277882_parsed.txt',
'hotel_277997_parsed.txt',
'hotel_278074_parsed.txt',
'hotel_278586_parsed.txt',
'hotel_278862_parsed.txt',
'hotel_279283_parsed.txt',
'hotel_279426_parsed.txt',
'hotel_279688_parsed.txt',
'hotel_279742_parsed.txt',
'hotel_279809_parsed.txt',
'hotel_280630_parsed.txt',
'hotel_280861_parsed.txt',
'hotel_280902_parsed.txt',
'hotel_280922_parsed.txt',
'hotel_280923_parsed.txt',
'hotel_281071_parsed.txt',
'hotel_281116_parsed.txt',
'hotel_281614_parsed.txt',
'hotel_281658_parsed.txt',
'hotel_281828_parsed.txt',
'hotel_281838_parsed.txt',
'hotel_281960_parsed.txt',
'hotel_282185_parsed.txt',
'hotel_282300_parsed.txt',
'hotel_282590_parsed.txt',
'hotel_282607_parsed.txt',
'hotel_282622_parsed.txt',
'hotel_282879_parsed.txt',
'hotel_283029_parsed.txt',
'hotel_283377_parsed.txt',
'hotel_283391_parsed.txt',
'hotel_283627_parsed.txt',
'hotel_284087_parsed.txt',
'hotel_284232_parsed.txt',
'hotel_284258_parsed.txt',
'hotel_284333_parsed.txt',
'hotel_284441_parsed.txt',
'hotel_284442_parsed.txt',
'hotel_284987_parsed.txt',
'hotel_285156_parsed.txt',
'hotel_285755_parsed.txt',
'hotel_285955_parsed.txt',
'hotel_285961_parsed.txt',
'hotel_285964_parsed.txt',
'hotel_285998_parsed.txt',
'hotel_286161_parsed.txt',
'hotel_286358_parsed.txt',
'hotel_286542_parsed.txt',
'hotel_286582_parsed.txt',
'hotel_287670_parsed.txt',
'hotel_288592_parsed.txt',
'hotel_288850_parsed.txt',
'hotel_289007_parsed.txt',
'hotel_289010_parsed.txt',
'hotel_289019_parsed.txt',
'hotel_289202_parsed.txt',
'hotel_289342_parsed.txt',
'hotel_289421_parsed.txt',
'hotel_289578_parsed.txt',
'hotel_289670_parsed.txt',
'hotel_290014_parsed.txt',
'hotel_290385_parsed.txt',
'hotel_291267_parsed.txt',
'hotel_291444_parsed.txt',
'hotel_291544_parsed.txt',
'hotel_291590_parsed.txt',
'hotel_292142_parsed.txt',
'hotel_292158_parsed.txt',
'hotel_292828_parsed.txt',
'hotel_292867_parsed.txt',
'hotel_292892_parsed.txt',
'hotel_292923_parsed.txt',
'hotel_294612_parsed.txt',
'hotel_295624_parsed.txt',
'hotel_295625_parsed.txt',
'hotel_296175_parsed.txt',
'hotel_296344_parsed.txt',
'hotel_296606_parsed.txt',
'hotel_296607_parsed.txt',
'hotel_296915_parsed.txt',
'hotel_296916_parsed.txt',
'hotel_297791_parsed.txt',
'hotel_299128_parsed.txt',
'hotel_299199_parsed.txt',
'hotel_299526_parsed.txt',
'hotel_299534_parsed.txt',
'hotel_299568_parsed.txt',
'hotel_299592_parsed.txt',
'hotel_299606_parsed.txt',
'hotel_299735_parsed.txt',
'hotel_299764_parsed.txt',
'hotel_299851_parsed.txt',
'hotel_300050_parsed.txt',
'hotel_300154_parsed.txt',
'hotel_300319_parsed.txt',
'hotel_300459_parsed.txt',
'hotel_300840_parsed.txt',
'hotel_300844_parsed.txt',
'hotel_300855_parsed.txt',
'hotel_300859_parsed.txt',
'hotel_301028_parsed.txt',
'hotel_301250_parsed.txt',
'hotel_301279_parsed.txt',
'hotel_301378_parsed.txt',
'hotel_301381_parsed.txt',
'hotel_301382_parsed.txt',
'hotel_301413_parsed.txt',
'hotel_301431_parsed.txt',
'hotel_301468_parsed.txt',
'hotel_301478_parsed.txt',
'hotel_301573_parsed.txt',
'hotel_301577_parsed.txt',
'hotel_301581_parsed.txt',
'hotel_301583_parsed.txt',
'hotel_301590_parsed.txt',
'hotel_301619_parsed.txt',
'hotel_301647_parsed.txt',
'hotel_301648_parsed.txt',
'hotel_301649_parsed.txt',
'hotel_301657_parsed.txt',
'hotel_301674_parsed.txt',
'hotel_301677_parsed.txt',
'hotel_301680_parsed.txt',
'hotel_301762_parsed.txt',
'hotel_301770_parsed.txt',
'hotel_301787_parsed.txt',
'hotel_301789_parsed.txt',
'hotel_301803_parsed.txt',
'hotel_301883_parsed.txt',
'hotel_301897_parsed.txt',
'hotel_301911_parsed.txt',
'hotel_301923_parsed.txt',
'hotel_301929_parsed.txt',
'hotel_302012_parsed.txt',
'hotel_302020_parsed.txt',
'hotel_302040_parsed.txt',
'hotel_302109_parsed.txt',
'hotel_302130_parsed.txt',
'hotel_302133_parsed.txt',
'hotel_302137_parsed.txt',
'hotel_302139_parsed.txt',
'hotel_302144_parsed.txt',
'hotel_302175_parsed.txt',
'hotel_302231_parsed.txt',
'hotel_302249_parsed.txt',
'hotel_302294_parsed.txt',
'hotel_302322_parsed.txt',
'hotel_302331_parsed.txt',
'hotel_302343_parsed.txt',
'hotel_302385_parsed.txt',
'hotel_302387_parsed.txt',
'hotel_302392_parsed.txt',
'hotel_302434_parsed.txt',
'hotel_302435_parsed.txt',
'hotel_302511_parsed.txt',
'hotel_302638_parsed.txt',
'hotel_302653_parsed.txt',
'hotel_302835_parsed.txt',
'hotel_302853_parsed.txt',
'hotel_302918_parsed.txt',
'hotel_302919_parsed.txt',
'hotel_302931_parsed.txt',
'hotel_302934_parsed.txt',
'hotel_302985_parsed.txt',
'hotel_302990_parsed.txt',
'hotel_303032_parsed.txt',
'hotel_303033_parsed.txt',
'hotel_304284_parsed.txt',
'hotel_304289_parsed.txt',
'hotel_304305_parsed.txt',
'hotel_304310_parsed.txt',
'hotel_304485_parsed.txt',
'hotel_304528_parsed.txt',
'hotel_304546_parsed.txt',
'hotel_304611_parsed.txt',
'hotel_304646_parsed.txt',
'hotel_305068_parsed.txt',
'hotel_305273_parsed.txt',
'hotel_305290_parsed.txt',
'hotel_305293_parsed.txt',
'hotel_305294_parsed.txt',
'hotel_305303_parsed.txt',
'hotel_305304_parsed.txt',
'hotel_305313_parsed.txt',
'hotel_305349_parsed.txt',
'hotel_305360_parsed.txt',
'hotel_305364_parsed.txt',
'hotel_305365_parsed.txt',
'hotel_305370_parsed.txt',
'hotel_305371_parsed.txt',
'hotel_305372_parsed.txt',
'hotel_305379_parsed.txt',
'hotel_305486_parsed.txt',
'hotel_305520_parsed.txt',
'hotel_305582_parsed.txt',
'hotel_305584_parsed.txt',
'hotel_305809_parsed.txt',
'hotel_305810_parsed.txt',
'hotel_305812_parsed.txt',
'hotel_305813_parsed.txt',
'hotel_305854_parsed.txt',
'hotel_305861_parsed.txt',
'hotel_305862_parsed.txt',
'hotel_305877_parsed.txt',
'hotel_305893_parsed.txt',
'hotel_305905_parsed.txt',
'hotel_305906_parsed.txt',
'hotel_305907_parsed.txt',
'hotel_305909_parsed.txt',
'hotel_305928_parsed.txt',
'hotel_305931_parsed.txt',
'hotel_305934_parsed.txt',
'hotel_305944_parsed.txt',
'hotel_306120_parsed.txt',
'hotel_306143_parsed.txt',
'hotel_306150_parsed.txt',
'hotel_306166_parsed.txt',
'hotel_306173_parsed.txt',
'hotel_306174_parsed.txt',
'hotel_306175_parsed.txt',
'hotel_306176_parsed.txt',
'hotel_306179_parsed.txt',
'hotel_306180_parsed.txt',
'hotel_306186_parsed.txt',
'hotel_306375_parsed.txt',
'hotel_306377_parsed.txt',
'hotel_306482_parsed.txt',
'hotel_306610_parsed.txt',
'hotel_306831_parsed.txt',
'hotel_306836_parsed.txt',
'hotel_306838_parsed.txt',
'hotel_307326_parsed.txt',
'hotel_307328_parsed.txt',
'hotel_307332_parsed.txt',
'hotel_307355_parsed.txt',
'hotel_307368_parsed.txt',
'hotel_307375_parsed.txt',
'hotel_307381_parsed.txt',
'hotel_307541_parsed.txt',
'hotel_307557_parsed.txt',
'hotel_307562_parsed.txt',
'hotel_307563_parsed.txt',
'hotel_307566_parsed.txt',
'hotel_307569_parsed.txt',
'hotel_307570_parsed.txt',
'hotel_307571_parsed.txt',
'hotel_307574_parsed.txt',
'hotel_307575_parsed.txt',
'hotel_307577_parsed.txt',
'hotel_307581_parsed.txt',
'hotel_307592_parsed.txt',
'hotel_307610_parsed.txt',
'hotel_307616_parsed.txt',
'hotel_308393_parsed.txt',
'hotel_308405_parsed.txt',
'hotel_308406_parsed.txt',
'hotel_308407_parsed.txt',
'hotel_308408_parsed.txt',
'hotel_308412_parsed.txt',
'hotel_308420_parsed.txt',
'hotel_308432_parsed.txt',
'hotel_308433_parsed.txt',
'hotel_308456_parsed.txt',
'hotel_308723_parsed.txt',
'hotel_308771_parsed.txt',
'hotel_309124_parsed.txt',
'hotel_309153_parsed.txt',
'hotel_309180_parsed.txt',
'hotel_309351_parsed.txt',
'hotel_309355_parsed.txt',
'hotel_309442_parsed.txt',
'hotel_309502_parsed.txt',
'hotel_309580_parsed.txt',
'hotel_309916_parsed.txt',
'hotel_309917_parsed.txt',
'hotel_310251_parsed.txt',
'hotel_310302_parsed.txt',
'hotel_310303_parsed.txt',
'hotel_310451_parsed.txt',
'hotel_310780_parsed.txt',
'hotel_310867_parsed.txt',
'hotel_312451_parsed.txt',
'hotel_312457_parsed.txt',
'hotel_313039_parsed.txt',
'hotel_313044_parsed.txt',
'hotel_313573_parsed.txt',
'hotel_313883_parsed.txt',
'hotel_313884_parsed.txt',
'hotel_314854_parsed.txt',
'hotel_317155_parsed.txt',
'hotel_317396_parsed.txt',
'hotel_317477_parsed.txt',
'hotel_319066_parsed.txt',
'hotel_319712_parsed.txt',
'hotel_320013_parsed.txt',
'hotel_320038_parsed.txt',
'hotel_320079_parsed.txt',
'hotel_320080_parsed.txt',
'hotel_320488_parsed.txt',
'hotel_320581_parsed.txt',
'hotel_321151_parsed.txt',
'hotel_325334_parsed.txt',
'hotel_325383_parsed.txt',
'hotel_325490_parsed.txt',
'hotel_325491_parsed.txt',
'hotel_325502_parsed.txt',
'hotel_325519_parsed.txt',
'hotel_325634_parsed.txt',
'hotel_325790_parsed.txt',
'hotel_450266_parsed.txt',
'hotel_454952_parsed.txt',
'hotel_455460_parsed.txt',
'hotel_456558_parsed.txt',
'hotel_456987_parsed.txt',
'hotel_472078_parsed.txt',
'hotel_478252_parsed.txt',
'hotel_478253_parsed.txt',
'hotel_482632_parsed.txt',
'hotel_482693_parsed.txt',
'hotel_483102_parsed.txt',
'hotel_483134_parsed.txt',
'hotel_483282_parsed.txt',
'hotel_483700_parsed.txt',
'hotel_486788_parsed.txt',
'hotel_487644_parsed.txt',
'hotel_488853_parsed.txt',
'hotel_489057_parsed.txt',
'hotel_489096_parsed.txt',
'hotel_490876_parsed.txt',
'hotel_496106_parsed.txt',
'hotel_497689_parsed.txt',
'hotel_498018_parsed.txt',
'hotel_498185_parsed.txt',
'hotel_498233_parsed.txt',
'hotel_498328_parsed.txt',
'hotel_498395_parsed.txt',
'hotel_498911_parsed.txt',
'hotel_498929_parsed.txt',
'hotel_501108_parsed.txt',
'hotel_501335_parsed.txt',
'hotel_501344_parsed.txt',
'hotel_501434_parsed.txt',
'hotel_502108_parsed.txt',
'hotel_502408_parsed.txt',
'hotel_503002_parsed.txt',
'hotel_503136_parsed.txt',
'hotel_503506_parsed.txt',
'hotel_505238_parsed.txt',
'hotel_505846_parsed.txt',
'hotel_506158_parsed.txt',
'hotel_506292_parsed.txt',
'hotel_506418_parsed.txt',
'hotel_506652_parsed.txt',
'hotel_507339_parsed.txt',
'hotel_508162_parsed.txt',
'hotel_510378_parsed.txt',
'hotel_513122_parsed.txt',
'hotel_514340_parsed.txt',
'hotel_518280_parsed.txt',
'hotel_518349_parsed.txt',
'hotel_518441_parsed.txt',
'hotel_523998_parsed.txt',
'hotel_526766_parsed.txt',
'hotel_528508_parsed.txt',
'hotel_529517_parsed.txt',
'hotel_529682_parsed.txt',
'hotel_529918_parsed.txt',
'hotel_530096_parsed.txt',
'hotel_530147_parsed.txt',
'hotel_530406_parsed.txt',
'hotel_530530_parsed.txt',
'hotel_534638_parsed.txt',
'hotel_534764_parsed.txt',
'hotel_542696_parsed.txt',
'hotel_542974_parsed.txt',
'hotel_543153_parsed.txt',
'hotel_543169_parsed.txt',
'hotel_543207_parsed.txt',
'hotel_543518_parsed.txt',
'hotel_548045_parsed.txt',
'hotel_548458_parsed.txt',
'hotel_549445_parsed.txt',
'hotel_549454_parsed.txt',
'hotel_549547_parsed.txt',
'hotel_550019_parsed.txt',
'hotel_551322_parsed.txt',
'hotel_553884_parsed.txt',
'hotel_555224_parsed.txt',
'hotel_555283_parsed.txt',
'hotel_555420_parsed.txt',
'hotel_556595_parsed.txt',
'hotel_556833_parsed.txt',
'hotel_557165_parsed.txt',
'hotel_557193_parsed.txt',
'hotel_558003_parsed.txt',
'hotel_558796_parsed.txt',
'hotel_559387_parsed.txt',
'hotel_559392_parsed.txt',
'hotel_559593_parsed.txt',
'hotel_559726_parsed.txt',
'hotel_560516_parsed.txt',
'hotel_563485_parsed.txt',
'hotel_564652_parsed.txt',
'hotel_564868_parsed.txt',
'hotel_565550_parsed.txt',
'hotel_566077_parsed.txt',
'hotel_570888_parsed.txt',
'hotel_571526_parsed.txt',
'hotel_572190_parsed.txt',
'hotel_572859_parsed.txt',
'hotel_572865_parsed.txt',
'hotel_573158_parsed.txt',
'hotel_573658_parsed.txt',
'hotel_574406_parsed.txt',
'hotel_574449_parsed.txt',
'hotel_575483_parsed.txt',
'hotel_575999_parsed.txt',
'hotel_577645_parsed.txt',
'hotel_578225_parsed.txt',
'hotel_578305_parsed.txt',
'hotel_578306_parsed.txt',
'hotel_578319_parsed.txt',
'hotel_578371_parsed.txt',
'hotel_579136_parsed.txt',
'hotel_579210_parsed.txt',
'hotel_579774_parsed.txt',
'hotel_579806_parsed.txt',
'hotel_580687_parsed.txt',
'hotel_581477_parsed.txt',
'hotel_581505_parsed.txt',
'hotel_581873_parsed.txt',
'hotel_582083_parsed.txt',
'hotel_582208_parsed.txt',
'hotel_582371_parsed.txt',
'hotel_582392_parsed.txt',
'hotel_582479_parsed.txt',
'hotel_582505_parsed.txt',
'hotel_582667_parsed.txt',
'hotel_583028_parsed.txt',
'hotel_583034_parsed.txt',
'hotel_583280_parsed.txt',
'hotel_583286_parsed.txt',
'hotel_583662_parsed.txt',
'hotel_583733_parsed.txt',
'hotel_583963_parsed.txt',
'hotel_584407_parsed.txt',
'hotel_584452_parsed.txt',
'hotel_585139_parsed.txt',
'hotel_585204_parsed.txt',
'hotel_585414_parsed.txt',
'hotel_585836_parsed.txt',
'hotel_586662_parsed.txt',
'hotel_586770_parsed.txt',
'hotel_586835_parsed.txt',
'hotel_587052_parsed.txt',
'hotel_587150_parsed.txt',
'hotel_587612_parsed.txt',
'hotel_588475_parsed.txt',
'hotel_589462_parsed.txt',
'hotel_589493_parsed.txt',
'hotel_590144_parsed.txt',
'hotel_590208_parsed.txt',
'hotel_590284_parsed.txt',
'hotel_590411_parsed.txt',
'hotel_593661_parsed.txt',
'hotel_594629_parsed.txt',
'hotel_594928_parsed.txt',
'hotel_595373_parsed.txt',
'hotel_595594_parsed.txt',
'hotel_595677_parsed.txt',
'hotel_596310_parsed.txt',
'hotel_596364_parsed.txt',
'hotel_596508_parsed.txt',
'hotel_596760_parsed.txt',
'hotel_596991_parsed.txt',
'hotel_597573_parsed.txt',
'hotel_599275_parsed.txt',
'hotel_599363_parsed.txt',
'hotel_600113_parsed.txt',
'hotel_600224_parsed.txt',
'hotel_600604_parsed.txt',
'hotel_601231_parsed.txt',
'hotel_601262_parsed.txt',
'hotel_601289_parsed.txt',
'hotel_601350_parsed.txt',
'hotel_601439_parsed.txt',
'hotel_601486_parsed.txt',
'hotel_601550_parsed.txt',
'hotel_601686_parsed.txt',
'hotel_601762_parsed.txt',
'hotel_602155_parsed.txt',
'hotel_602600_parsed.txt',
'hotel_603094_parsed.txt',
'hotel_603110_parsed.txt',
'hotel_603376_parsed.txt',
'hotel_603403_parsed.txt',
'hotel_604488_parsed.txt',
'hotel_604492_parsed.txt',
'hotel_604501_parsed.txt',
'hotel_607160_parsed.txt',
'hotel_607162_parsed.txt',
'hotel_607470_parsed.txt',
'hotel_609500_parsed.txt',
'hotel_609760_parsed.txt',
'hotel_610494_parsed.txt',
'hotel_610805_parsed.txt',
'hotel_610848_parsed.txt',
'hotel_611114_parsed.txt',
'hotel_611193_parsed.txt',
'hotel_611703_parsed.txt',
'hotel_611782_parsed.txt',
'hotel_612263_parsed.txt',
'hotel_613399_parsed.txt',
'hotel_613711_parsed.txt',
'hotel_614078_parsed.txt',
'hotel_614236_parsed.txt',
'hotel_614244_parsed.txt',
'hotel_614361_parsed.txt',
'hotel_614392_parsed.txt',
'hotel_614395_parsed.txt',
'hotel_614746_parsed.txt',
'hotel_614962_parsed.txt',
'hotel_615153_parsed.txt',
'hotel_615969_parsed.txt',
'hotel_615974_parsed.txt',
'hotel_618139_parsed.txt',
'hotel_618542_parsed.txt',
'hotel_618996_parsed.txt',
'hotel_619681_parsed.txt',
'hotel_619946_parsed.txt',
'hotel_620038_parsed.txt',
'hotel_620136_parsed.txt',
'hotel_620703_parsed.txt',
'hotel_621308_parsed.txt',
'hotel_621785_parsed.txt',
'hotel_622666_parsed.txt',
'hotel_623246_parsed.txt',
'hotel_623893_parsed.txt',
'hotel_624043_parsed.txt',
'hotel_625715_parsed.txt',
'hotel_625726_parsed.txt',
'hotel_626262_parsed.txt',
'hotel_626311_parsed.txt',
'hotel_626377_parsed.txt',
'hotel_626456_parsed.txt',
'hotel_630305_parsed.txt',
'hotel_630409_parsed.txt',
'hotel_630596_parsed.txt',
'hotel_630817_parsed.txt',
'hotel_632118_parsed.txt',
'hotel_632421_parsed.txt',
'hotel_632657_parsed.txt',
'hotel_632770_parsed.txt',
'hotel_633539_parsed.txt',
'hotel_633625_parsed.txt',
'hotel_634260_parsed.txt',
'hotel_634263_parsed.txt',
'hotel_634363_parsed.txt',
'hotel_635006_parsed.txt',
'hotel_635080_parsed.txt',
'hotel_636331_parsed.txt',
'hotel_638765_parsed.txt',
'hotel_638834_parsed.txt',
'hotel_638900_parsed.txt',
'hotel_639686_parsed.txt',
'hotel_646310_parsed.txt',
'hotel_646326_parsed.txt',
'hotel_647354_parsed.txt',
'hotel_647813_parsed.txt',
'hotel_647855_parsed.txt',
'hotel_648108_parsed.txt',
'hotel_649076_parsed.txt',
'hotel_649099_parsed.txt',
'hotel_649857_parsed.txt',
'hotel_649871_parsed.txt',
'hotel_651045_parsed.txt',
'hotel_651595_parsed.txt',
'hotel_652518_parsed.txt',
'hotel_652607_parsed.txt',
'hotel_653138_parsed.txt',
'hotel_654030_parsed.txt',
'hotel_655846_parsed.txt',
'hotel_656349_parsed.txt',
'hotel_656772_parsed.txt',
'hotel_659532_parsed.txt',
'hotel_660350_parsed.txt',
'hotel_661034_parsed.txt',
'hotel_662124_parsed.txt',
'hotel_662193_parsed.txt',
'hotel_662530_parsed.txt',
'hotel_663083_parsed.txt',
'hotel_667612_parsed.txt',
'hotel_669122_parsed.txt',
'hotel_671552_parsed.txt',
'hotel_672600_parsed.txt',
'hotel_673049_parsed.txt',
'hotel_674915_parsed.txt',
'hotel_675157_parsed.txt',
'hotel_675165_parsed.txt',
'hotel_676408_parsed.txt',
'hotel_677036_parsed.txt',
'hotel_677173_parsed.txt',
'hotel_677260_parsed.txt',
'hotel_677598_parsed.txt',
'hotel_678328_parsed.txt',
'hotel_72572_parsed.txt',
'hotel_72579_parsed.txt',
'hotel_72586_parsed.txt',
'hotel_734757_parsed.txt',
'hotel_735480_parsed.txt',
'hotel_736553_parsed.txt',
'hotel_736575_parsed.txt',
'hotel_73718_parsed.txt',
'hotel_73727_parsed.txt',
'hotel_73739_parsed.txt',
'hotel_73757_parsed.txt',
'hotel_73787_parsed.txt',
'hotel_73799_parsed.txt',
'hotel_73821_parsed.txt',
'hotel_73855_parsed.txt',
'hotel_739096_parsed.txt',
'hotel_73923_parsed.txt',
'hotel_73943_parsed.txt',
'hotel_73947_parsed.txt',
'hotel_73950_parsed.txt',
'hotel_73957_parsed.txt',
'hotel_73985_parsed.txt',
'hotel_74051_parsed.txt',
'hotel_74583_parsed.txt',
'hotel_74626_parsed.txt',
'hotel_754229_parsed.txt',
'hotel_75662_parsed.txt',
'hotel_758191_parsed.txt',
'hotel_76061_parsed.txt',
'hotel_76083_parsed.txt',
'hotel_76442_parsed.txt',
'hotel_77055_parsed.txt',
'hotel_77264_parsed.txt',
'hotel_77270_parsed.txt',
'hotel_77274_parsed.txt',
'hotel_77629_parsed.txt',
'hotel_77638_parsed.txt',
'hotel_77700_parsed.txt',
'hotel_77714_parsed.txt',
'hotel_77775_parsed.txt',
'hotel_777807_parsed.txt',
'hotel_77804_parsed.txt',
'hotel_77827_parsed.txt',
'hotel_77866_parsed.txt',
'hotel_77917_parsed.txt',
'hotel_77944_parsed.txt',
'hotel_78046_parsed.txt',
'hotel_781663_parsed.txt',
'hotel_78682_parsed.txt',
'hotel_78688_parsed.txt',
'hotel_78694_parsed.txt',
'hotel_793789_parsed.txt',
'hotel_794396_parsed.txt',
'hotel_79500_parsed.txt',
'hotel_80083_parsed.txt',
'hotel_80087_parsed.txt',
'hotel_80275_parsed.txt',
'hotel_804847_parsed.txt',
'hotel_80747_parsed.txt',
'hotel_80756_parsed.txt',
'hotel_80771_parsed.txt',
'hotel_80774_parsed.txt',
'hotel_80780_parsed.txt',
'hotel_80784_parsed.txt',
'hotel_80786_parsed.txt',
'hotel_80788_parsed.txt',
'hotel_80793_parsed.txt',
'hotel_80797_parsed.txt',
'hotel_80799_parsed.txt',
'hotel_80802_parsed.txt',
'hotel_80808_parsed.txt',
'hotel_80836_parsed.txt',
'hotel_80864_parsed.txt',
'hotel_80879_parsed.txt',
'hotel_80912_parsed.txt',
'hotel_80917_parsed.txt',
'hotel_80920_parsed.txt',
'hotel_80925_parsed.txt',
'hotel_80930_parsed.txt',
'hotel_80937_parsed.txt',
'hotel_80983_parsed.txt',
'hotel_80987_parsed.txt',
'hotel_80990_parsed.txt',
'hotel_80999_parsed.txt',
'hotel_81004_parsed.txt',
'hotel_81019_parsed.txt',
'hotel_81022_parsed.txt',
'hotel_81035_parsed.txt',
'hotel_81038_parsed.txt',
'hotel_81042_parsed.txt',
'hotel_81049_parsed.txt',
'hotel_81082_parsed.txt',
'hotel_81087_parsed.txt',
'hotel_81103_parsed.txt',
'hotel_81110_parsed.txt',
'hotel_81114_parsed.txt',
'hotel_81126_parsed.txt',
'hotel_81141_parsed.txt',
'hotel_81165_parsed.txt',
'hotel_81169_parsed.txt',
'hotel_81170_parsed.txt',
'hotel_81177_parsed.txt',
'hotel_81192_parsed.txt',
'hotel_81204_parsed.txt',
'hotel_81209_parsed.txt',
'hotel_81215_parsed.txt',
'hotel_81237_parsed.txt',
'hotel_81241_parsed.txt',
'hotel_81246_parsed.txt',
'hotel_81249_parsed.txt',
'hotel_81251_parsed.txt',
'hotel_81315_parsed.txt',
'hotel_81363_parsed.txt',
'hotel_813649_parsed.txt',
'hotel_81367_parsed.txt',
'hotel_81375_parsed.txt',
'hotel_81377_parsed.txt',
'hotel_81394_parsed.txt',
'hotel_81397_parsed.txt',
'hotel_81409_parsed.txt',
'hotel_81416_parsed.txt',
'hotel_81418_parsed.txt',
'hotel_81444_parsed.txt',
'hotel_81450_parsed.txt',
'hotel_81459_parsed.txt',
'hotel_81461_parsed.txt',
'hotel_81466_parsed.txt',
'hotel_81480_parsed.txt',
'hotel_81483_parsed.txt',
'hotel_81503_parsed.txt',
'hotel_81511_parsed.txt',
'hotel_81514_parsed.txt',
'hotel_81520_parsed.txt',
'hotel_81522_parsed.txt',
'hotel_81529_parsed.txt',
'hotel_81531_parsed.txt',
'hotel_81553_parsed.txt',
'hotel_81669_parsed.txt',
'hotel_81765_parsed.txt',
'hotel_81768_parsed.txt',
'hotel_81782_parsed.txt',
'hotel_81803_parsed.txt',
'hotel_81809_parsed.txt',
'hotel_81976_parsed.txt',
'hotel_81985_parsed.txt',
'hotel_82105_parsed.txt',
'hotel_82114_parsed.txt',
'hotel_82116_parsed.txt',
'hotel_82578_parsed.txt',
'hotel_84064_parsed.txt',
'hotel_84440_parsed.txt',
'hotel_84455_parsed.txt',
'hotel_84502_parsed.txt',
'hotel_84522_parsed.txt',
'hotel_84561_parsed.txt',
'hotel_84993_parsed.txt',
'hotel_85003_parsed.txt',
'hotel_85005_parsed.txt',
'hotel_85007_parsed.txt',
'hotel_85027_parsed.txt',
'hotel_85029_parsed.txt',
'hotel_85031_parsed.txt',
'hotel_85046_parsed.txt',
'hotel_85147_parsed.txt',
'hotel_85161_parsed.txt',
'hotel_85189_parsed.txt',
'hotel_85192_parsed.txt',
'hotel_85193_parsed.txt',
'hotel_85204_parsed.txt',
'hotel_85205_parsed.txt',
'hotel_86951_parsed.txt',
'hotel_86957_parsed.txt',
'hotel_86959_parsed.txt',
'hotel_86966_parsed.txt',
'hotel_86969_parsed.txt',
'hotel_86970_parsed.txt',
'hotel_86973_parsed.txt',
'hotel_86978_parsed.txt',
'hotel_86983_parsed.txt',
'hotel_86984_parsed.txt',
'hotel_87008_parsed.txt',
'hotel_87011_parsed.txt',
'hotel_87015_parsed.txt',
'hotel_87016_parsed.txt',
'hotel_87017_parsed.txt',
'hotel_87018_parsed.txt',
'hotel_87024_parsed.txt',
'hotel_87031_parsed.txt',
'hotel_87040_parsed.txt',
'hotel_87044_parsed.txt',
'hotel_87052_parsed.txt',
'hotel_87072_parsed.txt',
'hotel_87076_parsed.txt',
'hotel_87084_parsed.txt',
'hotel_87090_parsed.txt',
'hotel_87091_parsed.txt',
'hotel_87095_parsed.txt',
'hotel_87097_parsed.txt',
'hotel_87099_parsed.txt',
'hotel_87102_parsed.txt',
'hotel_87104_parsed.txt',
'hotel_87108_parsed.txt',
'hotel_87111_parsed.txt',
'hotel_87115_parsed.txt',
'hotel_87119_parsed.txt',
'hotel_87147_parsed.txt',
'hotel_87149_parsed.txt',
'hotel_89033_parsed.txt',
'hotel_89049_parsed.txt',
'hotel_89050_parsed.txt',
'hotel_89053_parsed.txt',
'hotel_89054_parsed.txt',
'hotel_89064_parsed.txt',
'hotel_89083_parsed.txt',
'hotel_89091_parsed.txt',
'hotel_89096_parsed.txt',
'hotel_89101_parsed.txt',
'hotel_89115_parsed.txt',
'hotel_89118_parsed.txt',
'hotel_89119_parsed.txt',
'hotel_89130_parsed.txt',
'hotel_89143_parsed.txt',
'hotel_89147_parsed.txt',
'hotel_89148_parsed.txt',
'hotel_89150_parsed.txt',
'hotel_89152_parsed.txt',
'hotel_89155_parsed.txt',
'hotel_89157_parsed.txt',
'hotel_89158_parsed.txt',
'hotel_89568_parsed.txt',
'hotel_89575_parsed.txt',
'hotel_89585_parsed.txt',
'hotel_89592_parsed.txt',
'hotel_89600_parsed.txt',
'hotel_89602_parsed.txt',
'hotel_89619_parsed.txt',
'hotel_89620_parsed.txt',
'hotel_897108_parsed.txt',
'hotel_90015_parsed.txt',
'hotel_90017_parsed.txt',
'hotel_90108_parsed.txt',
'hotel_90159_parsed.txt',
'hotel_93025_parsed.txt',
'hotel_93034_parsed.txt',
'hotel_93047_parsed.txt',
'hotel_93051_parsed.txt',
'hotel_93116_parsed.txt',
'hotel_93146_parsed.txt',
'hotel_93147_parsed.txt',
'hotel_93164_parsed.txt',
'hotel_93230_parsed.txt',
'hotel_93242_parsed.txt',
'hotel_93247_parsed.txt',
'hotel_93335_parsed.txt',
'hotel_93338_parsed.txt',
'hotel_93340_parsed.txt',
'hotel_93435_parsed.txt',
'hotel_93457_parsed.txt',
'hotel_93459_parsed.txt',
'hotel_93460_parsed.txt',
'hotel_93467_parsed.txt',
'hotel_93477_parsed.txt',
'hotel_93507_parsed.txt',
'hotel_93534_parsed.txt',
'hotel_93569_parsed.txt',
'hotel_93589_parsed.txt',
'hotel_93593_parsed.txt',
'hotel_939153_parsed.txt',
'hotel_940460_parsed.txt',
'hotel_94326_parsed.txt',
'hotel_94330_parsed.txt',
'hotel_94344_parsed.txt',
'hotel_94349_parsed.txt',
'hotel_94350_parsed.txt',
'hotel_943738_parsed.txt',
'hotel_94399_parsed.txt',
'hotel_947611_parsed.txt',
'hotel_949988_parsed.txt',
'hotel_967157_parsed.txt',
'hotel_98606_parsed.txt',
'hotel_98629_parsed.txt',
'hotel_98639_parsed.txt',
'hotel_98640_parsed.txt',
'hotel_98641_parsed.txt',
'hotel_98644_parsed.txt',
'hotel_98675_parsed.txt',
'hotel_98679_parsed.txt',
'hotel_98694_parsed.txt',
'hotel_98702_parsed.txt',
'hotel_98710_parsed.txt',
'hotel_98717_parsed.txt',
'hotel_98719_parsed.txt',
'hotel_98726_parsed.txt',
'hotel_98727_parsed.txt',
'hotel_98728_parsed.txt',
'hotel_98731_parsed.txt',
'hotel_99368_parsed.txt',
'hotel_99371_parsed.txt',
'hotel_99392_parsed.txt',
'hotel_99466_parsed.txt',
'hotel_99762_parsed.txt',]





#------------------------------------------------------------------------------------------
#                                   1. Data Extraction
#------------------------------------------------------------------------------------------

ratingsnew = []
for x in range(0, 1847):
    
    
    f1 = io.open(hotel[x],'r',encoding='utf-8')
    filename1 = (f1.read()).encode('utf-8')
# Need our files in utf-8 encoding.
    
    
    p = re.compile(ur'(?<=<Rating>)\d')
# Regex for scraping the overall rating after the word "Rating" appearing
# in the hotel review files downloaded.
    
    ratings = re.findall(p, filename1)
# Using the regular expression module in python to find the compiled regex
# above.
    ratingsnew = ratingsnew + ratings
# Adding this scraped informtion into a list format identified as "ratingsnew".




contentnew = []
for x in range(0, 1847):
    
    f2 = io.open(hotel[x],'r',encoding='utf-8')
    filename2 = (f2.read()).encode('utf-8')
    filename2 = filename2.replace (',','')
    
    p = re.compile(ur'(?<=<Content>).*')
# Same as above but now finding the text after "Content".
    
    content = re.findall(p, filename2)
    
    contentnew = contentnew + content
# Adding all the contents scraped into the 'contentnew' list.




TripDataSet = list(zip(ratingsnew,contentnew))
# Joining the two lists for ratings and content.
df = pd.DataFrame(data = TripDataSet, columns=['Sentiment','Content'])
# Converting into pandas Dataframe for other pre-processing steps to take place
df.to_csv('TripDataPandas.csv',encoding = 'utf-8',index=False, header=False)





#------------------------------------------------------------------------------------------
#   2. Data Relabelling, Removal of Non-english reviews, Removal of Incomplete reviews
#
#------------------------------------------------------------------------------------------



# df1= pd.read_csv('TripDataPandas.csv', header = None)
df1 = pd.read_csv('TripDataPandas.csv',encoding = 'utf-8', names =['Sentiment','Content'])
df1 = df1[df1['Sentiment'] != 3]
df1 = df1.reset_index(drop=True)



pd.options.mode.chained_assignment = None  # default='warn'
# Turning off the chained assignment error for the labelling of sentiment into positive or
# negative. This causes zero errors within label assignment when turned on. Only warning
# appears.

for x in range (0,df1.shape[0]):
    if df1['Sentiment'][x] > 3:
        df1['Sentiment'][x] = 'POS'
    else: 
        df1['Sentiment'][x] = 'NEG' 



df1 = df1.drop([8843]) 
df1 = df1.drop([69184]) 
df1 = df1.drop([143336])
df1 = df1.drop([160926])
# Have to drop 4 rows of reviews and sentiments here as they seem to cause errors
# when detecting langauge. These errors caused by when the langdetect tool is faced with
# only numbers within a text which was the case here. This would return the error of
# 'No features in text."

df1 = df1.reset_index(drop=True)
# Resetting of indexing involved in labelling row number in pandas.



for x in range (0,df1.shape[0]):

    lang = detect (df1['Content'][x])
# Using the python module langdetect to detect language of reviews so that
# non-english reviews may be removed.
    

    if lang == "en": 
        df1['Content'][x]
    else: 
        df1 = df1.drop([x])
# Dropping of non-english reviews.
        
        
df1 = df1.reset_index(drop=True)


pattern = ur'showReview'
# Defining the regex for finding reviews that are incomplete, that are labelled as showReview in the
# content of the review.

for x in range (0,df1.shape[0]):

    match = re.search(pattern, df1["Content"][x])
    if match:
        df1 = df1.drop([x])
    # Dropping if the regex pattern is matched.
    else:
        df1["Content"][x]




df1 = df1.reset_index(drop=True)
df1.to_csv('MODELLING_FINAL.csv',encoding='utf-8', header=False, index=False)
# Daving pandas dataframe onto a csv file.





#------------------------------------------------------------------------------------------
#                3. Conversion to an equal number of reviews (30,000 each)
#------------------------------------------------------------------------------------------


dfPOS = pd.read_csv('MODELLING_FINAL.csv', encoding='utf-8', header = None, names = ['Sentiment','Content'])
dfPOS = dfPOS[dfPOS['Sentiment'] != 'NEG']
# Dropping all Negative reviews from dfPOS
dfPOS = dfPOS.reset_index(drop=True)

dfNEG = pd.read_csv('MODELLING_FINAL.csv', encoding='utf-8', header = None, names = ['Sentiment','Content'])
dfNEG = dfNEG[dfNEG['Sentiment'] != 'POS']
# Dropping all Positive reviews from dfNEG
dfNEG = dfNEG.reset_index(drop=True)

dfPOS = dfPOS.ix[0:29999]
# Choosing 30K reviews to match Negative review count

frames = [dfNEG, dfPOS]

dfboth = pd.concat(frames)
# Joining both Negative and Positive pandas dataframes to create dfboth.

dfboth = dfboth.reindex(np.random.permutation(dfboth.index))
# Randomising rows as when rows joined together that are just added on.
dfboth = dfboth.reset_index(drop=True)

dfboth.to_csv('Ready_for_3.csv',encoding='utf-8', header=False, index=False)
         





#------------------------------------------------------------------------------------------
#                           4. Expanding contractive words
#------------------------------------------------------------------------------------------

df = pd.read_csv('Ready_for_3.csv', encoding='utf-8', header = None, names = ['Sentiment','Content'])


for x in range(0,df.shape[0]):
    df['Content'][x] =  (df['Content'][x]).lower()
# Lowercasing of all text in reviews so that the expansion below catches more contractive words
    
    
re_repl = {
    r"\bdoesn't\b": "does not",
    r"\bisn't\b": "is not",
    r"\bwasn't\b": "was not",
    r"\bshouldn't\b": "should not",
    r"\bwouldn't\b": "would not",
    r"\bweren't\b": "were not",
    r"\bcouldn't\b": "could not",
    r"\bwon't\b": "will not",
    r"\bcan't\b": "can not",
    r"\bcannot\b": "can not",
    r"\bdon't\b": "do not",
    r"\bdidn't\b": "did not",
    r"\bhasn't\b": "has not",
    r"\bhaven't\b": "have not",
    r"\bhadn't\b": "had not",
    r"\baren't\b": "are not",
    r"\bneedn't\b": "need not",
    r"\bmustn't\b": "must not",
    
}
# Expanding contractive words so that the words "not" is revealed


for r, repl in re_repl.items():
    
    for x in range (0,df.shape[0]):

      df['Content'][x] = re.sub(r,repl,df['Content'][x])
# Using the tools of the module re to subsititute contractions into their full meaning.
            
df.to_csv('Ready_for_4.csv',encoding='utf-8', header=False, index=False)






#------------------------------------------------------------------------------------------
#              4. Relabelling of Positve and Negative reviews (POS=1, NEG=0)
#------------------------------------------------------------------------------------------

df = pd.read_csv('Ready_for_4.csv', encoding='utf-8', header = None)
# Do not load the column names here as they are not required anymore and will cause problems when ready for
# testing.

data = DataFrame(df)
data = data.reindex(np.random.permutation(data.index))
data = data.reset_index(drop=True)

for x in range (0,data.shape[0]):
    if data[0][x] == 'POS':
        data[0][x] = 1
    else: 
        data[0][x] = 0
# Using a for loop to label POS sentiments as equal to 1 and NEG sentiments as equal to 0.
        
data.to_csv('Final_Testing_Data.csv',encoding='utf-8', header=False, index=False)





#------------------------------------------------------------------------------------------
#                           5. Modelling & Testing
#------------------------------------------------------------------------------------------

df = pd.read_csv ('Final_Testing_Data.csv', encoding='utf-8', header = None)
# Again do not load the column names here as they are not required anymore and will cause
# problems when ready for testing.


sentiword = sentiword()
# Loading of the SentiWordNet dictionary of words to allow sentiment scoring of words.

dictionary_file = "dictionary.json"
try:
    dictionary = json.load(open(dictionary_file, "r"))
except IOError:
    dictionary = {}
# The above is creating a json file that will be used for creating a dictionary for
# tagged words, this hence saving time on retagging words every instance the system is run.




class LexicalVectorizer(BaseEstimator):
# Building of the Vectorizer that will extract the features needed for Negation and
# scoring to be used in testing.

    def get_feature_names(self):
        return np.array(['POS','NEG','NEU', 'ADJ.COUNT','NEG.COUNT'])
# Defining of feature names.
                      

    def fit(self, documents, y=None):
        return self
# Fitting only returns self here.
    
    def _sentiment_extractor(self, d):
# This is the object needed to get the semantic orientation of a review.
        sent = tuple(nltk.word_tokenize(d))
        if dictionary is not None:
            if d in dictionary:
                word_pos = dictionary[d]
            else:
                dictionary[d] = word_pos = nltk.pos_tag(sent)
        else:
            word_pos = nltk.pos_tag(sent)
# If the words are not found in the dictionary then the they are tagged.

        pos_scores = []
        neg_scores = []

        adjectives = 0.
        negationcount = 0.
        
        negation = 1.
        negatedword= 0
       

        for w, t in word_pos:
            tag_type = None
            p, n = 0, 0

            if w ==("not"):
                negation= -1
                tag_type = 'NEGATION'
                negationcount += 1 
            elif w ==("no"):
                negation= -1
                tag_type = 'NEGATION'
            elif w == ("none"):
                negation= -1
                tag_type = 'NEGATION'
                negationcount += 1 
            elif w ==("nothing"):
                negation= -1
                tag_type = 'NEGATION'
                negationcount += 1 
            elif w == ("never"):
                negation= -1
                tag_type = 'NEGATION'
                negationcount += 1 
            elif w ==("nowhere"):
                negation= -1
                tag_type = 'NEGATION'
                negationcount += 1

# First checking if the above negation words are found. If they are found and followed
# by an adjective (sentiment words) then this word is negated and its sentiment polarity
# value is flipped.

            elif t.startswith("JJ") and negation == -1:
# By setting negation value from before when a negation word is identified and if now
# found with an adjective this is word is now negated
                tag_type = "a"
                negatedword = 1
# This word is now labelled as being negated.
                adjectives += 1
            elif t.startswith("JJ"):
                tag_type = "a"
                adjectives += 1
#            elif t.startswith("RB"):
#                tag_type = "r"
#                adverbs+= 1
#            elif t.startswith("VB"):
#                tag_type = "v"
#                verbs += 1
#            elif t.startswith("NN"):
#                tag_type = "n"
#                nouns += 1
# If the other tag types need to be added to the classification process it is done this way



            if tag_type is not None:
                senti_tag = "%s/%s" % (tag_type, w)
# Tagging of the word into its respective part of speech tag that is used in SentiWordNet

                if senti_tag in sentiword:
                    p, n = sentiword[senti_tag]
# SentiWord value of word is extracted


                     
            if negatedword ==1 and tag_type != 'NEGATION' :
                pos_scores.append(n)
                neg_scores.append(p)
# If a word is negated it's sentiword score is added into the opposite sentiment
                negatedword =0
            elif sent_pos_type=="a":
                pos_vals.append(p)
                neg_vals.append(n)
# On the other hand if it isn't negated its sentiword score goes into the right class
#            elif sent_pos_type=="r":
#                pos_vals.append(p)
#                neg_vals.append(n)
# This is also needed if more tags types need to be introduced e.g. Adverbs are added here.
            else :
                continue

        l = len(sent)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            avg_pos_val = np.mean(pos_scores)
# Warning supressed when no adjectives are found and mean of empty list is trying
# to be found
        if math.isnan(avg_pos_val) == True:
            avg_pos_val = 0
        
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            avg_neg_val = np.mean(neg_scores)
        
        if math.isnan(avg_neg_val) == True:
            avg_neg_val = 0


        final_avg= 1 - (avg_pos_val + avg_neg_val)
        if math.isnan(final_avg) == True:
            final_avg = 0

# If the value of the average is not recognised (nan) then it is set to equal zero
        

        return [round(final_avg,5), round(avg_pos_val,5), round(avg_neg_val,5), round((adjectives / l),5), round((negationcount /l),5)]
    
    def transform(self, documents):
# This object transforms the document of values into it's array so that it can be
# used for testing
        obj_val, pos_val, neg_val, adjectives, negationcount = np.array(
            [self._sentiment_extractor(d) for d in documents]).T

        result = np.array(
            [obj_val, pos_val, neg_val, adjectives, negationcount]).T
        

        return result




Tfidf = TfidfVectorizer()
Lex_Vect = LexicalVectorizer()
# Assigning variable names to the two vectorizers

Combined_Features = FeatureUnion([('Tfidf', Tfidf),('Lexical_Vect', Lex_Vect)])
# Creation of a feature union of both feature extraction methods so that they may be used
# in conjunction with one another in a pipeline.

#clf = linear_model.SGDCLassifier()
#clf = BernoulliNB()
clf = svm.LinearSVC()


pipeline = Pipeline([('comb', Combined_Features) ,('clf', clf)])
# pipeline = Pipeline([('comb', Combined_Features),('sparse_to_dense', Dense) ,('clf', clf)])
# The pipeline above only to be used with GaussianNB.


k_fold = KFold(n=len(df), n_folds=6)
# The data is split into 6 folds and a test is done on each fold using cross validation.
for train_indices, test_indices in k_fold:
    train_text = df.iloc[train_indices][1].values
    train_y = df.iloc[train_indices][0].values.astype(str)
    
    
    test_text = df.iloc[test_indices][1].values
    test_y = df.iloc[test_indices][0].values.astype(str)
    
pipeline.fit(train_text,train_y)
# Fitting the pipeline here to the training data that has been produced via the kfold method above

predictions = pipeline.predict(test_text)
# Finally the prediction of the sentiment's of the test text's supplied in "text_text"



print (metrics.classification_report
       (test_y, predictions,digits=4))

