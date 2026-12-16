# A launch with programs of several modules

fake_owl_compile_and_embed(rayGenCode rayGen.cpp)
fake_owl_compile_and_embed(sphereCode sphere.cpp)
fake_owl_compile_and_embed(trianglesCode triangles.cpp)

add_executable(fake_owl_multi_module hostCode.cpp ${rayGenCode} ${sphereCode} ${trianglesCode})
target_link_libraries(fake_owl_multi_module ${fakeOwl_LIBRARY})
target_include_directories(fake_owl_multi_module PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_test(NAME multi_module COMMAND fake_owl_multi_module)
if (WIN32)
    set_tests_properties(multi_module PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:owl>")
endif()
