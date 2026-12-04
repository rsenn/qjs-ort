# Install.cmake: install rules that have to produce a file at install time,
# when the prefix is known (`cmake --install --prefix DIR`, DESTDIR).

#
# install_script_rewrite <SCRIPT> <DESTINATION> [RENAME <NAME>] [PERMISSIONS <PERM>...]
#                        REPLACE <FROM> <TO> [<FROM> <TO> ...]
#
# Install SCRIPT (relative to the current source directory) into DESTINATION
# (relative to the install prefix) with every FROM replaced by TO, as plain
# text, in the order given. PERMISSIONS defaults to rwxr-xr-x. Use it for
# a script whose relative imports point at the source layout, such as
# '../nn/nn.js', and must point at the installed one.
#
# FROM and TO are printable ASCII and may hold quotes and '$', but no ';'
# (cmake_parse_arguments would split it). A FROM that is not found is an
# error at install time, so a script that changed under the helper is noticed.
#
function(install_script_rewrite SCRIPT DESTINATION)
  cmake_parse_arguments(ARG "" "RENAME" "REPLACE;PERMISSIONS" ${ARGN})

  if(NOT ARG_PERMISSIONS)
    set(ARG_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()

  list(LENGTH ARG_REPLACE _n)
  math(EXPR _odd "${_n} % 2")

  if(NOT ARG_REPLACE OR _odd)
    message(FATAL_ERROR "install_script_rewrite: REPLACE needs pairs of <FROM> <TO>")
  endif()

  get_filename_component(_src "${SCRIPT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

  if(ARG_RENAME)
    set(_name "${ARG_RENAME}")
  else()
    get_filename_component(_name "${SCRIPT}" NAME)
  endif()

  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_src}")

  # the pairs travel as a list whose items are hex encoded, so no quoting survives to be wrong
  set(_pairs "")

  foreach(_s ${ARG_REPLACE})
    if(NOT "${_s}" MATCHES "^[ -~]+$")
      message(FATAL_ERROR "install_script_rewrite: '${_s}' is empty or not printable ASCII")
    endif()

    string(HEX "${_s}" _h)
    list(APPEND _pairs "${_h}")
  endforeach()

  string(MAKE_C_IDENTIFIER "${DESTINATION}/${_name}" _id)

  install(CODE "
    set(_pairs \"${_pairs}\")
    file(READ \"${_src}\" _text)
    while(_pairs)
      list(POP_FRONT _pairs _fh _th)
      string(REGEX MATCHALL \"..\" _fb \"\${_fh}\")
      string(REGEX MATCHALL \"..\" _tb \"\${_th}\")
      set(_from \"\")
      set(_to \"\")
      foreach(_b \${_fb})
        math(EXPR _d \"0x\${_b}\")
        string(ASCII \${_d} _c)
        string(APPEND _from \"\${_c}\")
      endforeach()
      foreach(_b \${_tb})
        math(EXPR _d \"0x\${_b}\")
        string(ASCII \${_d} _c)
        string(APPEND _to \"\${_c}\")
      endforeach()
      string(FIND \"\${_text}\" \"\${_from}\" _at)
      if(_at LESS 0)
        message(FATAL_ERROR \"install_script_rewrite: '\${_from}' not found in ${_src}\")
      endif()
      string(REPLACE \"\${_from}\" \"\${_to}\" _text \"\${_text}\")
    endwhile()
    set(_tmp \"${CMAKE_CURRENT_BINARY_DIR}/install-rewrite-${_id}\")
    file(WRITE \"\${_tmp}/${_name}\" \"\${_text}\")
    file(INSTALL \"\${_tmp}/${_name}\" DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${DESTINATION}\" PERMISSIONS ${ARG_PERMISSIONS})
  ")
endfunction()
