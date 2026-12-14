# Runs a sample that writes a PNG into its working directory, then compares
# that PNG against a reference image. Called by CTest, see CMakeLists.txt.
#
# Variables: SAMPLE (executable), OUTPUT (PNG file name the sample writes),
# REFERENCE (reference PNG), IMGCMP (compare tool), WORK_DIR

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

execute_process(
    COMMAND "${SAMPLE}"
    WORKING_DIRECTORY "${WORK_DIR}"
    RESULT_VARIABLE result)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "${SAMPLE} failed: ${result}")
endif()

if (NOT EXISTS "${WORK_DIR}/${OUTPUT}")
    message(FATAL_ERROR "${SAMPLE} did not write ${OUTPUT}")
endif()

execute_process(
    COMMAND "${IMGCMP}" "${WORK_DIR}/${OUTPUT}" "${REFERENCE}" --diff "${WORK_DIR}/diff.png"
    RESULT_VARIABLE result)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "${OUTPUT} differs from ${REFERENCE} (see ${WORK_DIR})")
endif()
