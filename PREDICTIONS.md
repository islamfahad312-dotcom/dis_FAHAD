The prediction was made before training any students-
#prediction:

s3>s4>s2>s1 (performance: high to low)

#Reason:
**s3 uses a combination of gold data and soft labeling from teacher.This helps the student to learn not only the real answer but also the reasoning pattern(dark knowledge) from teacher.
**s4 uses a combination of gold data and soft labeling  .But it averages non top classes . Non top average makes the actual dark knowledge disappear.so actual reasoning cant be learnt.
So i expect it to be little lower than s3.
**s2 uses gold data and hard label from teacher . Hard label is model's top class. Gold data can have human error which can be overcome by hard label.
As s2 only uses top selection i expect its performance will be lower than s4
**s1 uses only gold data. As the student is small just feeding data without a teacher, wont help to boost its prediction.So i expect it will be slighly lower than s2.




