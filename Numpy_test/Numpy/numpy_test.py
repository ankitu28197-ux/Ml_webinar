# why a python list is not enough:-

import numpy as np
import time

nums = list(range(10_000_000))
arr = np.arange(10_000_000)

# t0 = time.time();sum(nums);print("list: ",time.time()-t0)
# t1 = time.time();arr.sum();print("numpy : ",time.time()-t1)


# Numpy arrays :-

arr1 = np.array([10,20,30,40]) # normal way of creating numpy array
print(arr1)

arr2 = np.arange(2,22,2) # Creating numpy array using arange function
print(arr2)

arr3 = np.zeros(5) #[0. 0. 0. 0. 0.]
print(arr3)

arr4 = np.ones(5)
print(arr4)   #[1. 1. 1. 1. 1.]

arr5 = np.linspace(0,20,5)
print(arr5) #[0. 5. 10. 15. 20.]


# Things to check on every array :-

m = np.arange(12).reshape(3,4)    # 2D array
print(m)

print(m.shape)#(3,4)
print(m.ndim)#2
print(m.dtype)#int64
print(m.size)#12


# Indexing and slicing in numpy arrray :-

a = np.array([10,20,30,40,50])

print(a[0])#10
print(a[-1])#50
print(a[1:4])#[20 30 40 50]
print(a[:3])#[10 20 30 40]
print(a[::2])#[10 30 50]

# in 2D array :-

b = np.array([[1,2,3],
      [4,5,6],
      [7,8,9]])

print(b[0,2])#3
print(b[2,2])#9
print(b[1,1])#5
print(b[:,2])#[3 6]


# Boolean mask :-

scores = np.array([34,56,43,27,85])
mask = scores>=50
print(mask)#[false,true,false,false,true]
print(scores[mask])#[56 85] only true values

print(scores[(scores>20) & (scores<60)])#[34 56 43 27]  always use "&" instead of "and"

       
# build aand inspect it :-

#(1) build an 1D arrar 5,10,15...upto 50 do not type the numbers.

arr7 = np.arange(5,55,5)
print(arr7)

#(2) Reshape it into two rows:-

b =arr7.reshape(2,5)
print(b)

# BROADCASTING :-

arr8 = np.array([10,20,30])
arr8*2
arr8+3
arr8/2

print(arr8.shape)
l = arr8.reshape(3,1) + np.array([0,1,2])
print(l)

# Ques :- Normalise a table by hand

arr11 = np.arange(12).reshape(3,4)

#(1) subtract each column mean from every row

h = arr11.mean(axis=0)/arr11.std(axis=0)
print(h)
print(h.mean(axis=0).round(6))



























# AXIS=0 and AXIS=1 

arr9 = np.arange(12).reshape(3,4)
print(arr9.mean(axis=0))# mean of every column
print(arr9.sum(axis=1))# sum of every row

# np.where :-

arr10 = np.array([56,76,38,93])
print(np.where(arr10>80,"ankit","rahul")) # ankit for true values and rahul for false values


# RANDOM NUMBERS:-

Ing = np.random.default_rng(42)
print(Ing.integers(0,100,5))  # same 5 random numbers every time when you set the seed for 42


