# ====================================================================
# debug 检测：全项目只在这里定义一次 IS_DEBUG
# ====================================================================
import sys


def is_debug():
    monitoring_tool_active_flag = False
    if hasattr(sys, "monitoring"):
        for monitoring_tool_id in range(0, 6):
            if sys.monitoring.get_tool(monitoring_tool_id) is not None:
                monitoring_tool_active_flag = True
                break
    debug_active_flag = (sys.gettrace() is not None or
                         sys.getprofile() is not None or
                         monitoring_tool_active_flag or
                         any(debugger_module_name in sys.modules
                             for debugger_module_name in ("debugpy", "pydevd", "pdb", "ipdb")))
    return debug_active_flag


IS_DEBUG = is_debug()
