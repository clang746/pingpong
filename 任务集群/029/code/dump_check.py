# -*- coding: utf-8 -*-
import csv

for r in csv.DictReader(open('/gemini/code/zoo/sapiens29/体检.csv', encoding='utf-8-sig')):
    print(r['video_id'], '| iou', r['iou_med'], '| score', r['score_med'],
          '| 肩肘腕髋膝踝脚', r['dist_med_肩'], r['dist_med_肘'], r['dist_med_腕'],
          r['dist_med_髋'], r['dist_med_膝'], r['dist_med_踝'], r['dist_med_脚'],
          '| seg', r['seg_on_person'], '| wrist臂', r['seg_wrist_arm'],
          '| wrist+衣', r['seg_wrist_arm_cloth'],
          '| normal', r['normal_unit_ratio'], '| depth', r['depth_rel_change_10f'],
          '| swap', r['swap_better'], '/', r['swap_total'])
