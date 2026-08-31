/**
  ******************************************************************************
  * @file    eye_data_params.h
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-08-31T14:23:19+0300
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */

#ifndef EYE_DATA_PARAMS_H
#define EYE_DATA_PARAMS_H

#include "ai_platform.h"

/*
#define AI_EYE_DATA_WEIGHTS_PARAMS \
  (AI_HANDLE_PTR(&ai_eye_data_weights_params[1]))
*/

#define AI_EYE_DATA_CONFIG               (NULL)


#define AI_EYE_DATA_ACTIVATIONS_SIZES \
  { 13600, }
#define AI_EYE_DATA_ACTIVATIONS_SIZE     (13600)
#define AI_EYE_DATA_ACTIVATIONS_COUNT    (1)
#define AI_EYE_DATA_ACTIVATION_1_SIZE    (13600)



#define AI_EYE_DATA_WEIGHTS_SIZES \
  { 23736, }
#define AI_EYE_DATA_WEIGHTS_SIZE         (23736)
#define AI_EYE_DATA_WEIGHTS_COUNT        (1)
#define AI_EYE_DATA_WEIGHT_1_SIZE        (23736)



#define AI_EYE_DATA_ACTIVATIONS_TABLE_GET() \
  (&g_eye_activations_table[1])

extern ai_handle g_eye_activations_table[1 + 2];



#define AI_EYE_DATA_WEIGHTS_TABLE_GET() \
  (&g_eye_weights_table[1])

extern ai_handle g_eye_weights_table[1 + 2];


#endif    /* EYE_DATA_PARAMS_H */
