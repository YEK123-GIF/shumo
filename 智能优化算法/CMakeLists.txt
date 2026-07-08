cmake_minimum_required(VERSION 3.10)

project(a)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(GA GA.cpp)
add_executable(GA_m GA_m.cpp)
add_executable(NSGA2 NSGA2.cpp)
add_executable(PSO PSO.cpp)
