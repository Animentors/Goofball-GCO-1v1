cmake_minimum_required(VERSION 3.22)

# goofball's RLBot v5 bot for Windows: GGLBot (the GigaLearn RLBot template) set up for goofball as buta trains it.
# It runs a model per mode, SHARED_HEAD.lt and POLICY.lt in models\1v1, models\2v2 and models\3v3 next to the exe (or
# one pair next to the exe for every mode), which `buta_ppo.exe --export-rlbot` writes.
project(GoofballBot)

# cpp-interface downloads FlatBuffers and RLBot's schema. Local copies (e.g. from a GGLBot build's _deps) skip that:
# -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS=... -DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS_SCHEMA=...
add_subdirectory(cpp-interface EXCLUDE_FROM_ALL)

file(GLOB_RECURSE GOOFBALL_BOT_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/inc/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/inc/*.cpp"

  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)

file(GLOB_RECURSE GOOFBALL_BOT_HEADERS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/inc/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.h"
)

add_executable(GoofballBot
  ${GOOFBALL_BOT_SOURCES}
  ${GOOFBALL_BOT_HEADERS}
)

target_compile_features(GoofballBot PRIVATE cxx_std_20)

target_include_directories(GoofballBot PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/inc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(GoofballBot PRIVATE RLBotCPP-static)
if(WIN32)
  target_link_libraries(GoofballBot PRIVATE winmm) # The halfway chat's ping (src/QuickChatSound.cpp).
endif()

# The LibTorch buta trains with: -DLIBTORCH_ROOT=".../buta/buta_env/Lib/site-packages/torch"
if(NOT DEFINED LIBTORCH_ROOT)
  message(FATAL_ERROR "LIBTORCH_ROOT not set. Pass -DLIBTORCH_ROOT=<the torch folder containing lib/ and share/>.")
endif()

set(Torch_DIR "${LIBTORCH_ROOT}/share/cmake/Torch")
if(NOT EXISTS "${Torch_DIR}/TorchConfig.cmake")
  message(FATAL_ERROR "Could not find TorchConfig.cmake at: ${Torch_DIR}/TorchConfig.cmake")
endif()
find_package(Torch REQUIRED CONFIG)

# Inference runs on the CPU, so only LibTorch's CPU libraries are linked. That keeps torch_cuda.dll (over 1 GB) out of
# the package and lets the bot run on machines without an NVIDIA GPU.
target_include_directories(GoofballBot SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(GoofballBot PRIVATE
  "${LIBTORCH_ROOT}/lib/torch_cpu.lib"
  "${LIBTORCH_ROOT}/lib/c10.lib"
)
target_compile_options(GoofballBot PRIVATE /utf-8 /bigobj)

# The botpack launcher (launcher/GoofballLauncher.cpp): finds RLBot's shared LibTorch (torch-archive), puts it on PATH and
# starts 000-runtime\GoofballBot.exe. Static runtime, so it needs nothing installed to start.
if(WIN32)
  add_executable(GoofballLauncher launcher/GoofballLauncher.cpp)
  target_compile_features(GoofballLauncher PRIVATE cxx_std_20)
  set_target_properties(GoofballLauncher PROPERTIES OUTPUT_NAME "GoofballGCO" MSVC_RUNTIME_LIBRARY "MultiThreaded")
  target_compile_definitions(GoofballLauncher PRIVATE UNICODE _UNICODE)
endif()

# src/vendor/scouting_report.hpp is bob's copy of buta's src/compat/scouting_report.hpp (see src/ScoutingReport.h).
set(BUTA_SCOUTING "${CMAKE_CURRENT_SOURCE_DIR}/../src/compat/scouting_report.hpp")
if(EXISTS "${BUTA_SCOUTING}")
  file(SHA256 "${BUTA_SCOUTING}" BUTA_SCOUTING_HASH)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/src/vendor/scouting_report.hpp" VENDOR_SCOUTING_HASH)
  if(NOT BUTA_SCOUTING_HASH STREQUAL VENDOR_SCOUTING_HASH)
    message(FATAL_ERROR "src/vendor/scouting_report.hpp differs from buta's src/compat/scouting_report.hpp; copy it over.")
  endif()
endif()
