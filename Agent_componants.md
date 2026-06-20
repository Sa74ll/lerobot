my_leader_left (sticker) = /dev/tty.usbmodem5AE60859771
leader_right = /dev/tty.usbmodem5B140296261

---

follower_left (sticker) = /dev/tty.usbmodem5A7C1223131
follower_right  = /dev/tty.usbmodem5A7C1205031



----

lerobot-calibrate --teleop.type=so101_leader  --teleop.port=/dev/tty.usbmodem5B140296261 --teleop.id=my_leader_right


lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5A7C1205031 --robot.id=my_follower_right
----


lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5A7C1205031 --robot.id=my_follower_right \
  --teleop.type=so101_leader  --teleop.port=/dev/tty.usbmodem5B140296261  --teleop.id=my_leader_right \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --display_data=true


lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5A7C1223131 --robot.id=my_follower_left \
  --teleop.type=so101_leader  --teleop.port=/dev/tty.usbmodem5AE60859771  --teleop.id=my_leader_left \
  --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --display_data=true
------
# ports final:

my_leader_left = /dev/tty.usbmodem5AE60859771
my_leader_right = /dev/tty.usbmodem5B140296261

my_follower_left = /dev/tty.usbmodem5A7C1223131
my_follower_right= /dev/tty.usbmodem5A

-----
## port



lerobot-teleoperate \
  --robot.type=bi_so_follower \
  --robot.id=follower \
  --robot.left_arm_config.port=/dev/tty.usbmodem5A7C1223131 \
  --robot.right_arm_config.port=/dev/tty.usbmodem5A7C1205031 \
  --robot.left_arm_config.cameras="{ wrist_left: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}" \
  --robot.right_arm_config.cameras="{ wrist_right: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, head: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=bi_so_leader \
  --teleop.id=leader \
  --teleop.left_arm_config.port=/dev/tty.usbmodem5AE60859771 \
  --teleop.right_arm_config.port=/dev/tty.usbmodem5B140296261 \
  --display_data=true




  cd /Users/saleh/Desktop/lerobot
  uv run python -m lerobot.async_inference.robot_client \
    --server_address=100.94.87.29:8080 \
    --robot.type=bi_so_follower \
    --robot.id=follower \
    --robot.left_arm_config.port=/dev/tty.usbmodem5A7C1223131 \
    --robot.right_arm_config.port=/dev/tty.usbmodem5A7C1205031 \
    --robot.left_arm_config.cameras="{ wrist_left: {type: opencv, index_or_path: 2, width: 320, height: 240, fps: 30}}" \
    --robot.right_arm_config.cameras="{ wrist_right: {type: opencv, index_or_path: 1, width: 320, height: 240, fps: 30}, head: {type:
  opencv, index_or_path: 0, width: 320, height: 240, fps: 30}}" \
    --task="pick up the cube on the right follower and then give it to the left follower then place it in the black tray" \
    --policy_type=smolvla \
    --pretrained_name_or_path=lerobot/smolvla_base \
    --policy_device=cuda \
    --actions_per_chunk=50 \
    --chunk_size_threshold=0.5 \
    --aggregate_fn_name=weighted_average \
    --debug_visualize_queue_size=True



    ---
python -m lerobot.async_inference.robot_client \
    --server_address=100.94.87.29:8080 \
    --robot.type=bi_so_follower --robot.id=follower \
    --robot.left_arm_config.port=/dev/tty.usbmodem5A7C1223131 \
    --robot.right_arm_config.port=/dev/tty.usbmodem5A7C1205031 \
    --robot.right_arm_config.cameras="{ wrist_right: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, head: {type:
  opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --task="pick up the cube" \
    --policy_type=smolvla --pretrained_name_or_path=lerobot/smolvla_base \
    --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
    --aggregate_fn_name=weighted_average --debug_visualize_queue_size=True \
    --remap "{ observation.images.right_wrist_right: observation.images.camera2, observation.images.right_head: observation.images.camera3}"



----------

lerobot-record \
  --robot.type=bi_so_follower \
  --robot.id=bimanual_follower \
    --robot.left_arm_config.port=/dev/tty.usbmodem5A7C1223131 \
    --robot.right_arm_config.port=/dev/tty.usbmodem5A7C1205031 \
  --robot.left_arm_config.cameras='{
      left_wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30},
      top:        {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}
  }' \
  --robot.right_arm_config.cameras='{
      right_wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}
  }' \
  --teleop.type=bi_so_leader \
  --teleop.id=bimanual_leader \
  --teleop.left_arm_config.port=/dev/tty.usbmodem5AE60859771 \
  --teleop.right_arm_config.port=/dev/tty.usbmodem5B140296261 \
  --dataset.repo_id=Sa74ll/tuwaiq_first_task \
  --dataset.push_to_hub=false \
  --dataset.single_task="Grab one of the markers and hand it to the other arm then place the maker in the basket" \
  --dataset.num_episodes=50 \
  --dataset.reset_time_s=20 \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --display_data=true \
  --play_sounds=true

  /dev/tty.usbmodem5A7C1223131