idf_component_register(SRCS "main.c"
                       INCLUDE_DIRS ".")

# 把 idf.py -DWIFI_SSID=... -DWIFI_PASS=... 传给编译器。
#
# Why this is needed: `idf.py -DXXX=yyy` sets a **CMake** variable named XXX.
# CMake variables are NOT automatically visible as C preprocessor macros, so
# without the lines below the credentials silently never reach main.c and the
# firmware falls back to the "YOUR_SSID" placeholder -- it then fails to join
# the AP, and the symptom looks like "the board is broken".
#
# Only forward them if they were actually provided, otherwise CMake warns
# about unused variables.
if(DEFINED ENV{WIFI_SSID} AND NOT "$ENV{WIFI_SSID}" STREQUAL "")
    set(WIFI_SSID "$ENV{WIFI_SSID}")
endif()
if(DEFINED ENV{WIFI_PASS} AND NOT "$ENV{WIFI_PASS}" STREQUAL "")
    set(WIFI_PASS "$ENV{WIFI_PASS}")
endif()

if(DEFINED WIFI_SSID)
    target_compile_definitions(${COMPONENT_LIB} PUBLIC WIFI_SSID="${WIFI_SSID}")
endif()
if(DEFINED WIFI_PASS)
    target_compile_definitions(${COMPONENT_LIB} PUBLIC WIFI_PASS="${WIFI_PASS}")
endif()
