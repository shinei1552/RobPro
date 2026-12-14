local task = {
  task = {
    task_name = "gpsr",
    display_name = "GPSR",
    description = "",
    author = "erasers",
  },


  programs = {
    shell = {
      display_name = "gpsr_task",
      description = "Run: rosrun robot_tasks gpsr.py",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws && docker compose run hsrb bash -ic "rosrun robot_tasks gpsr.py"',
          kill = "", 
          variables = {},
        },
      },
    },

    crispasr = {
      display_name = "CrispASR (host, outside container)",
      description = "crispasr_node",
      commands = {
        default = {
          template = 'export ROS_MASTER_URI=http://192.168.11.80:11311 && export ROS_IP=$(ip -4 -o addr show enp3s0 | awk \'{print $4}\' | cut -d/ -f1) && cd ~/erasers_ws/src/crispasr_ros && pixi run -e ros1 launch-server',
          kill = "",
          variables = {},
        },
      },
    },

    mic = {
      display_name = "Mic Node (host, outside container)",
      description = "mic_node",
      commands = {
        default = {
          template = 'export ROS_MASTER_URI=http://192.168.11.80:11311 && export ROS_IP=$(ip -4 -o addr show enp3s0 | awk \'{print $4}\' | cut -d/ -f1) && cd ~/erasers_ws/src/crispasr_ros && pixi run -e ros1 launch-audio-mic',
          kill = "",
          variables = {},
        },
      },
    },

    debug = {
      display_name = "Debug",
      description = "",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/ && docker compose run --rm hsrb bash',
          kill = "",
          variables = {},
        },
      },
    },

    navigation = {
      display_name = "Navigation",
      description = "",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/ && docker compose run --rm hsrb bash -ic "roslaunch navigation_start navigation.launch"',
          kill = "",
          variables = {},
        },
      },
    },

    follow_person = {
      display_name = "Follow Person",
      description = "leg_finder and human_follower for FollowPerson",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/ && docker compose run --rm hsrb bash -ic "roslaunch robot_tasks gpsr_follow_person.launch"',
          kill = "",
          variables = {},
        },
      },
    },


    xtion = {
      display_name = "Xtion",
      description = "",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/ && docker compose run --rm hsrb bash -ic "roslaunch erasers_xtion_republisher erasers_xtion_republisher.launch"',
          kill = "",
          variables = {},
        },
      },
    },


    vision = {
      display_name = "Vision",
      description = "",
      commands = {
        default = {
          template = 'ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/ && docker compose run --rm hsrb bash -ic "roslaunch erasers_vision erasersvision.launch"',
          kill = "",
          variables = {},
        },
      },
    },


    rtmo = {
      display_name = "RTMO",
      description = "",
      commands = {
        default = {
          template = "ROS_MASTER_URI=http://192.168.11.80:11311 && export NETWORK_IF=enp3s0 && cd ~/erasers_ws/src/rtmo_ros && docker compose up rtmo_ros",
          kill = "cd ~/erasers_ws/src/rtmo_ros && docker compose down rtmo_ros",
          variables = {},
        },
      },
    },
  },

  -- direction: "horizontal"=上下分割, "vertical"=左右分割
  layout = {
    direction = "vertical",
    panes = {
      { program = "shell" },
      {
        direction = "horizontal",
        panes = {
          { program = "mic" },
          { program = "crispasr" },
          { program = "navigation" },
          { program = "follow_person" },
          { program = "xtion" },
          { program = "vision" },
          { program = "rtmo" },
        },
      },
    },
  },
}

-- Standalone wezterm config support
-- When loaded directly via `wezterm --config-file <this file>`, auto-launches
-- this task. When dofile'd from wezterm.lua (_ERASERS_TASK_CONTEXT="library"),
-- returns the task data table as usual.
local ok, wezterm = pcall(require, "wezterm")
if ok and _G._ERASERS_TASK_CONTEXT ~= "library" then
  local lib = dofile(wezterm.home_dir .. "/erasers_ws/wezterm/lib.lua")
  local config = wezterm.config_builder()


  config.automatically_reload_config = true

  wezterm.on("gui-startup", function()
    lib.launch_task(task)
  end)

  return config
end

return task

