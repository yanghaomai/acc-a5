cmake_minimum_required(VERSION 3.20)
project(acc_a5 LANGUAGES C CXX)
set(A5_LLVM_CONFIG "" CACHE FILEPATH "Use llvm-config with a split static LLVM SDK")
if(A5_LLVM_CONFIG)
  function(llvm_query result)
    execute_process(COMMAND "${A5_LLVM_CONFIG}" ${ARGN}
                    OUTPUT_VARIABLE value OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
    set(${result} "${value}" PARENT_SCOPE)
  endfunction()
  llvm_query(LLVM_PACKAGE_VERSION --version)
  llvm_query(LLVM_INCLUDE_DIRS --includedir)
  llvm_query(llvm_libdir --libdir)
  llvm_query(llvm_flags --link-static --libs --system-libs core irreader transformutils support)
  separate_arguments(llvm_flags NATIVE_COMMAND "${llvm_flags}")
else()
  find_package(LLVM REQUIRED CONFIG)
endif()
message(STATUS "Using LLVM ${LLVM_PACKAGE_VERSION}")
add_library(a5-backend STATIC native/DynamicCopy.cpp native/Cube.cpp native/StaticPath.cpp native/Normalize.cpp native/Wrapper.cpp native/Machine.cpp native/BlockLayout.cpp native/PipeBarrierOpt.cpp native/Schedule.cpp native/VectorSchedule.cpp native/Isa.cpp native/Elf.cpp native/Vector.cpp native/VectorSSA.cpp)
target_compile_features(a5-backend PUBLIC cxx_std_17)
target_include_directories(a5-backend SYSTEM PUBLIC ${LLVM_INCLUDE_DIRS})
if(A5_LLVM_CONFIG)
  target_link_directories(a5-backend PUBLIC "${llvm_libdir}")
  target_link_libraries(a5-backend PUBLIC ${llvm_flags})
elseif(TARGET LLVM)
  target_link_libraries(a5-backend PUBLIC LLVM)
else()
  llvm_map_components_to_libnames(llvm_libs core irreader asmparser transformutils support)
  target_link_libraries(a5-backend PUBLIC ${llvm_libs})
endif()
target_include_directories(a5-backend PUBLIC native)
add_executable(acc-a5-native native/Main.cpp native/SimtScalar.cpp)
target_link_libraries(acc-a5-native PRIVATE a5-backend)
include(CTest)
if(BUILD_TESTING)
  add_executable(cube-unroll-test tests/native/CubeUnrollTest.cpp)
  target_link_libraries(cube-unroll-test PRIVATE a5-backend)
  add_test(NAME cube-unroll COMMAND cube-unroll-test)
  add_executable(machine-color-test tests/native/MachineColorTest.cpp)
  target_link_libraries(machine-color-test PRIVATE a5-backend)
  add_test(NAME machine-color COMMAND machine-color-test)
  add_executable(ub-analysis-test tests/native/UBAnalysisTest.cpp)
  target_link_libraries(ub-analysis-test PRIVATE a5-backend)
  add_test(NAME ub-analysis COMMAND ub-analysis-test)
  add_executable(cube-elf-test tests/native/CubeElfTest.cpp)
  target_link_libraries(cube-elf-test PRIVATE a5-backend)
  add_test(NAME cube-elf COMMAND cube-elf-test)
  add_executable(mixed-elf-test tests/native/MixedElfTest.cpp)
  target_link_libraries(mixed-elf-test PRIVATE a5-backend)
  add_test(NAME mixed-elf COMMAND mixed-elf-test)
  add_executable(instruction-roundtrip tools/instruction_roundtrip.cpp)
  target_link_libraries(instruction-roundtrip PRIVATE a5-backend)
  add_executable(machine-test tests/native/MachineTest.cpp)
  target_link_libraries(machine-test PRIVATE a5-backend)
  add_test(NAME machine COMMAND machine-test)
  add_executable(block-layout-test tests/native/BlockLayoutTest.cpp)
  target_link_libraries(block-layout-test PRIVATE a5-backend)
  add_test(NAME block-layout COMMAND block-layout-test)
  add_executable(pipe-barrier-opt-test tests/native/PipeBarrierOptTest.cpp)
  target_link_libraries(pipe-barrier-opt-test PRIVATE a5-backend)
  add_test(NAME pipe-barrier-opt COMMAND pipe-barrier-opt-test)
  add_executable(schedule-test tests/native/ScheduleTest.cpp)
  target_link_libraries(schedule-test PRIVATE a5-backend)
  add_test(NAME schedule COMMAND schedule-test)
  add_executable(vector-ssa-test tests/native/VectorSSATest.cpp)
  target_link_libraries(vector-ssa-test PRIVATE a5-backend)
  add_test(NAME vector-ssa COMMAND vector-ssa-test)
  add_executable(vector-trig-test tests/native/VectorTrigTest.cpp)
  target_link_libraries(vector-trig-test PRIVATE a5-backend)
  add_test(NAME vector-trig COMMAND vector-trig-test)
  add_executable(vector-schedule-test tests/native/VectorScheduleTest.cpp)
  target_link_libraries(vector-schedule-test PRIVATE a5-backend)
  add_test(NAME vector-schedule COMMAND vector-schedule-test)
  add_executable(control-test tests/native/ControlTest.cpp)
  target_link_libraries(control-test PRIVATE a5-backend)
  foreach(level 0 2)
    foreach(fixture flow guard)
      add_test(NAME compile-${fixture}-${level} COMMAND acc-a5-native -O${level}
               ${CMAKE_SOURCE_DIR}/tests/native/${fixture}.ll -o ${fixture}-${level}.elf)
      add_test(NAME run-${fixture}-${level} COMMAND control-test ${fixture}-${level}.elf)
      set_tests_properties(run-${fixture}-${level} PROPERTIES DEPENDS compile-${fixture}-${level})
    endforeach()
  endforeach()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME bf16-roundtrip COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_bf16.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME vf-offsets COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_vf_offsets.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME vector-div COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_vector_div.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME simt-scalar COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_simt_scalar.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME simt-scan COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_simt_scan.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME cmp-immediate COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_cmpi.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME mixed-entry COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_mixed.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME intercore COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_intercore.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME mixed-phi COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_mixed_phi.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME gm-transfer COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_gm_transfer.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME predicated-word COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_predicated_word.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME scalar-events COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_scalar_events.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME scalar-copy COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_scalar_copy.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME vf-reduction COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_vf_reduction.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME nested-cube COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_cube_nested.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME activation-vf COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_activation_vf.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME vector-fill COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_fill.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME cube-select COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_cube.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME merge-init COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_merge_init.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME loop-constants COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_loop_constants.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME static-path COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_static_path.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME constants COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_constants.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME ascendc-prologue COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_ascendc_prologue.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME ascendc-vector COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_ascendc_vector.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME m2-scalar COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_m2_scalar.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME tile-mask COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_tile_mask.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME ascendc-cube COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_ascendc_cube.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME w3-scalar COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_w3_scalar.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME ascendc-vf-loops COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_ascendc_vf_loops.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME ascendc-mixed COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_ascendc_mixed.py $<TARGET_FILE:acc-a5-native>)
  add_executable(isa-validate-test tests/native/IsaValidateTest.cpp)
  target_link_libraries(isa-validate-test PRIVATE a5-backend)
  add_test(NAME isa-validate COMMAND isa-validate-test)
  add_test(NAME isa-lowering COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_isa_lowering.py $<TARGET_FILE:acc-a5-native>)
  add_test(NAME opt-passes COMMAND ${Python3_EXECUTABLE} -B
           ${CMAKE_SOURCE_DIR}/tests/native/test_opt_passes.py $<TARGET_FILE:acc-a5-native>)
endif()
install(TARGETS acc-a5-native RUNTIME DESTINATION bin)
