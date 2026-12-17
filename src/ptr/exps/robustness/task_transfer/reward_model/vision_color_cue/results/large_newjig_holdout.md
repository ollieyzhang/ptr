ResNet18 Vision + F/T per hole, place_large_cam, old-jig + new-jig demos; accuracy, FP frames, FN frames, onset lag (frames) at P >= 0.85 [AUC]. Whole raw episodes.

old-jig evaluation ['episode_000', 'episode_001']: hole A 99.0%, 3, 3, 0.5 [AUC 1.00] | hole B 97.4%, 12, 4, 1.0 [AUC 1.00] | whole task (min of A,B) 98.9%, 2, 5, 1.5 [AUC 1.00] | rule trips (model/label) per episode: 1/1 1/1

new-jig held out ['episode_005', 'episode_011']: hole A 96.8%, 9, 7, 0.0 [AUC 0.99] | hole B 97.2%, 14, 0, 0.0 [AUC 1.00] | whole task (min of A,B) 96.8%, 9, 7, 0.0 [AUC 0.99] | rule trips (model/label) per episode: 1/1 1/1
