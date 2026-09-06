/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2025 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "cmsis_os.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include "ST7735.h"
#include "ST7735_Image.h"
#include "OV7725.h"
#include "BehaviorInfer.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* Alert policy -------------------------------------------------------------
   The model is 4-class; "unsafe" means it is not confident the driver is
   driving safely.  The threshold is on P(SAFE) rather than on argmax, so a
   split vote between two alarm classes still alarms.

   UNSAFE_HOLD_FRAMES debounces it.  Per-frame argmax flickers and a strobing
   LED is unreadable.  This is a placeholder for the duration-based decision
   layer, not a substitute for it: a real dwell threshold has to be derived
   from measured FPS. */
#define UNSAFE_SAFE_PCT    15U  /* a frame counts as not-safe below this P(SAFE) */

/* Dwell before alarming, per predicted class, in MILLISECONDS.
 *
 * Frames were the wrong unit: at 64 MHz a 5-frame debounce was about half a
 * second, and at 480 MHz the same 5 frames are ~65 ms. Time does not drift with
 * the clock or the frame rate.
 *
 * Per class, because the classes differ in what a normal duration is. Checking
 * a blind spot is a second or two of TURNING and is correct driving; two
 * seconds of TEXTING is not. Index by the argmax class. SAFE never alarms. */
static const uint16_t g_dwellMs[BEHAVIOR_N_CLASSES] = {
  0U,      /* SAFE    */
  1200U,   /* TALKING */
  1200U,   /* TEXTING */
  2500U    /* TURNING - deliberately the most tolerant */
};

#define SAFE_CLEAR_MS     500U  /* sustained safe for this long clears the alarm */

/* Decision window. The displayed state and the alarm both come from the MEAN
   probability over the last WINDOW_MS, not from the newest frame.  Averaging
   the probability vector rather than voting on argmax keeps the confidence
   information: two uncertain TEXTING frames should not outweigh one confident
   SAFE frame.  Bounded by time first, capacity second - WINDOW_CAP only caps
   memory if the frame rate is higher than expected. */
#define WINDOW_MS        1000U
#define WINDOW_CAP        128U

#define ALERT_MSG_SAFE    0x00U
#define ALERT_MSG_UNSAFE  0x01U

/* Model-input blit position (CLAUDE.md section 8). 96+64 = 160, 8+64 = 72. */
#define BLIT_X            96U
#define BLIT_Y             8U

/* Auto-cycling diagnostics screen: min/avg/max inference time, effective
   frame rate and dropped-frame count, for report measurements. No UART and
   no debugger on this board, so the LCD is the only way to read them back.
   Set to 0 to strike this back to today's always-normal-view behavior. */
#define SHOW_DIAGNOSTICS   1

#if SHOW_DIAGNOSTICS
#define DIAG_CYCLE_MS     15000U   /* full period */
#define DIAG_STATS_MS      5000U   /* portion of the period on the stats screen */
#endif

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/

DCMI_HandleTypeDef hdcmi;
DMA_HandleTypeDef hdma_dcmi;

I2C_HandleTypeDef hi2c1;

SPI_HandleTypeDef hspi4;

/* Definitions for defaultTask */
osThreadId_t defaultTaskHandle;
const osThreadAttr_t defaultTask_attributes = {
  .name = "defaultTask",
  .stack_size = 128 * 4,
  .priority = (osPriority_t) osPriorityNormal,
};
/* Definitions for imageProcessing */
osThreadId_t imageProcessingHandle;
const osThreadAttr_t imageProcessing_attributes = {
  .name = "imageProcessing",
  .stack_size = 1024 * 4,
  .priority = (osPriority_t) osPriorityNormal,
};
/* Definitions for reactionTask */
osThreadId_t reactionTaskHandle;
const osThreadAttr_t reactionTask_attributes = {
  .name = "reactionTask",
  .stack_size = 128 * 4,
  .priority = (osPriority_t) osPriorityNormal,
};
/* Definitions for CommunicationQueue */
osMessageQueueId_t CommunicationQueueHandle;
const osMessageQueueAttr_t CommunicationQueue_attributes = {
  .name = "CommunicationQueue"
};
/* USER CODE BEGIN PV */
  static uint8_t Button_RisingEdge_PC13(void);

 static OV7725_Config_t cam_cfg;
 static OV7725_Status_t cam_status = OV7725_ERR_PARAM;

 /* Completed frames travel from the DCMI ISR to imageProcessing as pointers. */
 static osMessageQueueId_t frameQueueHandle;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MPU_Config(void);
static void MX_GPIO_Init(void);
static void MX_DMA_Init(void);
static void MX_SPI4_Init(void);
static void MX_I2C1_Init(void);
static void MX_DCMI_Init(void);
void StartDefaultTask(void *argument);
void StartImageProcessing(void *argument);
void StartReactionTask(void *argument);

/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */

/* ---- decision window ---------------------------------------------------- */

typedef struct {
  uint32_t t;
  uint8_t  p[BEHAVIOR_N_CLASSES];
} WinSample;

static WinSample s_win[WINDOW_CAP];
static uint16_t  s_winHead;
static uint16_t  s_winCount;
static uint32_t  s_winSum[BEHAVIOR_N_CLASSES];

static void Window_Push(uint32_t now, const uint8_t *p)
{
  uint32_t i;

  while (s_winCount > 0U)
  {
    uint16_t tail = (uint16_t)((s_winHead + WINDOW_CAP - s_winCount) % WINDOW_CAP);
    bool expired = ((now - s_win[tail].t) > WINDOW_MS);

    if (!expired && (s_winCount < WINDOW_CAP))
    {
      break;
    }
    for (i = 0U; i < BEHAVIOR_N_CLASSES; i++)
    {
      s_winSum[i] -= s_win[tail].p[i];
    }
    s_winCount--;
  }

  s_win[s_winHead].t = now;
  for (i = 0U; i < BEHAVIOR_N_CLASSES; i++)
  {
    s_win[s_winHead].p[i] = p[i];
    s_winSum[i] += p[i];
  }
  s_winHead = (uint16_t)((s_winHead + 1U) % WINDOW_CAP);
  s_winCount++;
}

static uint8_t Window_Mean(uint8_t *meanPct)
{
  uint16_t n = (s_winCount > 0U) ? s_winCount : 1U;
  uint8_t best = 0U;
  uint32_t i;

  for (i = 0U; i < BEHAVIOR_N_CLASSES; i++)
  {
    meanPct[i] = (uint8_t)(s_winSum[i] / n);
    if (s_winSum[i] > s_winSum[best])
    {
      best = (uint8_t)i;
    }
  }
  return best;
}

static void Camera_FrameReady(uint8_t *frame, uint32_t bytes)
{
  (void)bytes;

  if (osMessageQueuePut(frameQueueHandle, &frame, 0U, 0U) != osOK)
  {
    OV7725_ReleaseFrame(frame);
  }
}

static uint8_t Button_RisingEdge_PC13(void)
{
  static uint8_t lastStable = 0;     // 0=released, 1=pressed
  static uint32_t lastTick = 0;
  const uint32_t debounce_ms = 30;

  uint8_t now = (HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_13) == GPIO_PIN_SET) ? 1 : 0;

  uint32_t t = osKernelGetTickCount();
  if ((t - lastTick) < debounce_ms)
    return 0;

  if (now != lastStable)
  {
    lastStable = now;
    lastTick = t;

    if (now == 1)  
      return 1;
  }

  return 0;
}


/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MPU Configuration--------------------------------------------------------*/
  MPU_Config();

  /* Enable the CPU Cache */

  /* Enable I-Cache---------------------------------------------------------*/
  SCB_EnableICache();

  /* Enable D-Cache---------------------------------------------------------*/
  SCB_EnableDCache();

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */
    __HAL_RCC_D2SRAM1_CLK_ENABLE();
  __HAL_RCC_D2SRAM2_CLK_ENABLE();
  __HAL_RCC_D2SRAM3_CLK_ENABLE();
  HAL_RCC_MCOConfig(RCC_MCO1, RCC_MCO1SOURCE_HSI, RCC_MCODIV_3);

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_DMA_Init();
  MX_SPI4_Init();
  MX_I2C1_Init();
  MX_DCMI_Init();
  /* USER CODE BEGIN 2 */

  hdma_dcmi.Init.FIFOMode      = DMA_FIFOMODE_DISABLE;
  hdma_dcmi.Init.MemBurst      = DMA_MBURST_SINGLE;
  hdma_dcmi.Init.PeriphBurst   = DMA_PBURST_SINGLE;
  if (HAL_DCMI_Init(&hdcmi) != HAL_OK) { Error_Handler(); }
  if (HAL_DMA_Init(&hdma_dcmi) != HAL_OK) { Error_Handler(); }
  __HAL_LINKDMA(&hdcmi, DMA_Handle, hdma_dcmi);
  if (HAL_DMA_Init(&hdma_dcmi) != HAL_OK) { Error_Handler(); }
  
  __HAL_LINKDMA(&hdcmi, DMA_Handle, hdma_dcmi);
  
  /* Display */
  LCD_BL_OFF();
  HAL_Delay(100);
  ST7735_Init(&hspi4);
  ST7735_Image_Init(&hspi4);
  LCD_BL_ON();
  ST7735_FillScreenFast(COLOR_BLACK);

  /* Camera */
  cam_cfg.hdcmi     = &hdcmi;
  cam_cfg.hi2c      = &hi2c1;
  cam_cfg.htim_xclk = NULL;            /* MCO1 on PA8 */
  cam_cfg.pwdn_port = GPIOA;           /* PA7 */
  cam_cfg.pwdn_pin  = GPIO_PIN_7;
  cam_cfg.rst_port  = NULL;            /* not routed */

  cam_status = OV7725_Init(&cam_cfg, OV7725_RES_QQVGA);
  HAL_Delay(200);

  if (cam_status != OV7725_OK)
  {
    ST7735_DrawStringBig(4, 4, "CAM ERR", COLOR_WHITE, COLOR_BLACK, 2);
  }
  /* USER CODE END 2 */

  /* Init scheduler */
  osKernelInitialize();

  /* USER CODE BEGIN RTOS_MUTEX */
  /* add mutexes, ... */
  /* USER CODE END RTOS_MUTEX */

  /* USER CODE BEGIN RTOS_SEMAPHORES */
  /* add semaphores, ... */
  /* USER CODE END RTOS_SEMAPHORES */

  /* USER CODE BEGIN RTOS_TIMERS */
  /* start timers, add new ones, ... */
  /* USER CODE END RTOS_TIMERS */

  /* Create the queue(s) */
  /* creation of CommunicationQueue */
  CommunicationQueueHandle = osMessageQueueNew (8, sizeof(uint8_t), &CommunicationQueue_attributes);

  /* USER CODE BEGIN RTOS_QUEUES */
  /* Must exist before the first frame can be posted, so it is created here
     rather than in USER CODE BEGIN 2 - capture is started from the task. */
  frameQueueHandle = osMessageQueueNew(OV7725_BUFFER_COUNT, sizeof(uint8_t *), NULL);
  /* USER CODE END RTOS_QUEUES */

  /* Create the thread(s) */
  /* creation of defaultTask */
  defaultTaskHandle = osThreadNew(StartDefaultTask, NULL, &defaultTask_attributes);

  /* creation of imageProcessing */
  imageProcessingHandle = osThreadNew(StartImageProcessing, NULL, &imageProcessing_attributes);

  /* creation of reactionTask */
  reactionTaskHandle = osThreadNew(StartReactionTask, NULL, &reactionTask_attributes);

  /* USER CODE BEGIN RTOS_THREADS */
  /* add threads, ... */
  /* USER CODE END RTOS_THREADS */

  /* USER CODE BEGIN RTOS_EVENTS */
  /* add events, ... */
  /* USER CODE END RTOS_EVENTS */

  /* Start scheduler */
  osKernelStart();

  /* We should never get here as control is now taken by the scheduler */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Supply configuration update enable
  */
  HAL_PWREx_ConfigSupply(PWR_LDO_SUPPLY);

  /** Configure the main internal regulator output voltage
  */
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);

  while(!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_DIV1;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 16;
  RCC_OscInitStruct.PLL.PLLN = 240;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 2;
  RCC_OscInitStruct.PLL.PLLR = 2;
  RCC_OscInitStruct.PLL.PLLRGE = RCC_PLL1VCIRANGE_2;
  RCC_OscInitStruct.PLL.PLLVCOSEL = RCC_PLL1VCOWIDE;
  RCC_OscInitStruct.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2
                              |RCC_CLOCKTYPE_D3PCLK1|RCC_CLOCKTYPE_D1PCLK1;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.SYSCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB3CLKDivider = RCC_APB3_DIV2;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_APB1_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_APB2_DIV2;
  RCC_ClkInitStruct.APB4CLKDivider = RCC_APB4_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_4) != HAL_OK)
  {
    Error_Handler();
  }
  HAL_RCC_MCOConfig(RCC_MCO1, RCC_MCO1SOURCE_HSI, RCC_MCODIV_1);
}

/**
  * @brief DCMI Initialization Function
  * @param None
  * @retval None
  */
static void MX_DCMI_Init(void)
{

  /* USER CODE BEGIN DCMI_Init 0 */

  /* USER CODE END DCMI_Init 0 */

  /* USER CODE BEGIN DCMI_Init 1 */

  /* USER CODE END DCMI_Init 1 */
  hdcmi.Instance = DCMI;
  hdcmi.Init.SynchroMode = DCMI_SYNCHRO_HARDWARE;
  hdcmi.Init.PCKPolarity = DCMI_PCKPOLARITY_RISING;
  hdcmi.Init.VSPolarity = DCMI_VSPOLARITY_HIGH;
  hdcmi.Init.HSPolarity = DCMI_HSPOLARITY_LOW;
  hdcmi.Init.CaptureRate = DCMI_CR_ALL_FRAME;
  hdcmi.Init.ExtendedDataMode = DCMI_EXTEND_DATA_8B;
  hdcmi.Init.JPEGMode = DCMI_JPEG_DISABLE;
  hdcmi.Init.ByteSelectMode = DCMI_BSM_ALL;
  hdcmi.Init.ByteSelectStart = DCMI_OEBS_ODD;
  hdcmi.Init.LineSelectMode = DCMI_LSM_ALL;
  hdcmi.Init.LineSelectStart = DCMI_OELS_ODD;
  if (HAL_DCMI_Init(&hdcmi) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN DCMI_Init 2 */

  /* USER CODE END DCMI_Init 2 */

}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.Timing = 0x307075B1;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.OwnAddress2Masks = I2C_OA2_NOMASK;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure Analogue filter
  */
  if (HAL_I2CEx_ConfigAnalogFilter(&hi2c1, I2C_ANALOGFILTER_ENABLE) != HAL_OK)
  {
    Error_Handler();
  }

  /** Configure Digital filter
  */
  if (HAL_I2CEx_ConfigDigitalFilter(&hi2c1, 0) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief SPI4 Initialization Function
  * @param None
  * @retval None
  */
static void MX_SPI4_Init(void)
{

  /* USER CODE BEGIN SPI4_Init 0 */

  /* USER CODE END SPI4_Init 0 */

  /* USER CODE BEGIN SPI4_Init 1 */

  /* USER CODE END SPI4_Init 1 */
  /* SPI4 parameter configuration*/
  hspi4.Instance = SPI4;
  hspi4.Init.Mode = SPI_MODE_MASTER;
  hspi4.Init.Direction = SPI_DIRECTION_2LINES_TXONLY;
  hspi4.Init.DataSize = SPI_DATASIZE_8BIT;
  hspi4.Init.CLKPolarity = SPI_POLARITY_LOW;
  hspi4.Init.CLKPhase = SPI_PHASE_1EDGE;
  hspi4.Init.NSS = SPI_NSS_SOFT;
  hspi4.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_8;
  hspi4.Init.FirstBit = SPI_FIRSTBIT_MSB;
  hspi4.Init.TIMode = SPI_TIMODE_DISABLE;
  hspi4.Init.CRCCalculation = SPI_CRCCALCULATION_DISABLE;
  hspi4.Init.CRCPolynomial = 0x0;
  hspi4.Init.NSSPMode = SPI_NSS_PULSE_DISABLE;
  hspi4.Init.NSSPolarity = SPI_NSS_POLARITY_LOW;
  hspi4.Init.FifoThreshold = SPI_FIFO_THRESHOLD_01DATA;
  hspi4.Init.TxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi4.Init.RxCRCInitializationPattern = SPI_CRC_INITIALIZATION_ALL_ZERO_PATTERN;
  hspi4.Init.MasterSSIdleness = SPI_MASTER_SS_IDLENESS_00CYCLE;
  hspi4.Init.MasterInterDataIdleness = SPI_MASTER_INTERDATA_IDLENESS_00CYCLE;
  hspi4.Init.MasterReceiverAutoSusp = SPI_MASTER_RX_AUTOSUSP_DISABLE;
  hspi4.Init.MasterKeepIOState = SPI_MASTER_KEEP_IO_STATE_DISABLE;
  hspi4.Init.IOSwap = SPI_IO_SWAP_DISABLE;
  if (HAL_SPI_Init(&hspi4) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN SPI4_Init 2 */

  /* USER CODE END SPI4_Init 2 */

}

/**
  * Enable DMA controller clock
  */
static void MX_DMA_Init(void)
{

  /* DMA controller clock enable */
  __HAL_RCC_DMA1_CLK_ENABLE();

  /* DMA interrupt init */
  /* DMA1_Stream0_IRQn interrupt configuration */
  HAL_NVIC_SetPriority(DMA1_Stream0_IRQn, 5, 0);
  HAL_NVIC_EnableIRQ(DMA1_Stream0_IRQn);

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOE_CLK_ENABLE();
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOD_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOE, GPIO_PIN_3|LCD_LED_Pin|LCD_CS_Pin|LCD_DC_Pin
                          |GPIO_PIN_15, GPIO_PIN_RESET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(CAM_PWDN_GPIO_Port, CAM_PWDN_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(GPIOD, GPIO_PIN_1|GPIO_PIN_2, GPIO_PIN_RESET);

  /*Configure GPIO pins : PE3 LCD_LED_Pin LCD_CS_Pin LCD_DC_Pin
                           PE15 */
  GPIO_InitStruct.Pin = GPIO_PIN_3|LCD_LED_Pin|LCD_CS_Pin|LCD_DC_Pin
                          |GPIO_PIN_15;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

  /*Configure GPIO pin : PC13 */
  GPIO_InitStruct.Pin = GPIO_PIN_13;
  GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(GPIOC, &GPIO_InitStruct);

  /*Configure GPIO pin : CAM_PWDN_Pin */
  GPIO_InitStruct.Pin = CAM_PWDN_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(CAM_PWDN_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pin : PA8 */
  GPIO_InitStruct.Pin = GPIO_PIN_8;
  GPIO_InitStruct.Mode = GPIO_MODE_AF_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
  GPIO_InitStruct.Alternate = GPIO_AF0_MCO;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /*Configure GPIO pins : PD1 PD2 */
  GPIO_InitStruct.Pin = GPIO_PIN_1|GPIO_PIN_2;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */
  GPIO_InitStruct.Pin = GPIO_PIN_10 | GPIO_PIN_11 | GPIO_PIN_13 | GPIO_PIN_15;
GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
GPIO_InitStruct.Pull = GPIO_NOPULL;
GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_HIGH;
HAL_GPIO_Init(GPIOE, &GPIO_InitStruct);

/* Default states */
HAL_GPIO_WritePin(GPIOE, GPIO_PIN_11, GPIO_PIN_SET);   // CS HIGH (inactive)
HAL_GPIO_WritePin(GPIOE, GPIO_PIN_13, GPIO_PIN_SET);   // DC HIGH (doesn't matter)
HAL_GPIO_WritePin(GPIOE, GPIO_PIN_10, GPIO_PIN_SET);   // RES HIGH (not in reset)

/* Backlight: try ON both ways (some modules are active LOW) */
HAL_GPIO_WritePin(GPIOE, GPIO_PIN_15, GPIO_PIN_SET); 
  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */

/* USER CODE END 4 */

/* USER CODE BEGIN Header_StartDefaultTask */
/**
  * @brief  Function implementing the defaultTask thread.
  * @param  argument: Not used
  * @retval None
  */
/* USER CODE END Header_StartDefaultTask */
void StartDefaultTask(void *argument)
{
  /* USER CODE BEGIN 5 */
for(;;)
  {
    osDelay(1000);
  }
  /* USER CODE END 5 */
}

/* USER CODE BEGIN Header_StartImageProcessing */
/**
* @brief Function implementing the imageProcessing thread.
* @param argument: Not used
* @retval None
*/
/* USER CODE END Header_StartImageProcessing */
void StartImageProcessing(void *argument)
{
  /* USER CODE BEGIN StartImageProcessing */

  uint8_t alertId = ALERT_MSG_UNSAFE;
  uint8_t *frame;
  BehaviorResult res;
  bool aiReady;
  bool unsafeState = false;
  uint8_t runClass = BEHAVIOR_SAFE;   /* class currently being held */
  uint32_t runStart = 0U;             /* HAL tick when that run began */
  uint8_t winMean[BEHAVIOR_N_CLASSES];
  uint8_t winTop;

#if SHOW_DIAGNOSTICS
  uint32_t statMinMs          = 0xFFFFFFFFU;
  uint32_t statMaxMs          = 0U;
  uint32_t statSumMs          = 0U;
  uint32_t statCount          = 0U;
  uint32_t statFirstFrameTick = 0U;
  bool     statHaveFirstFrame = false;
  bool     statShowingStats   = false; 
#endif

  if (cam_status == OV7725_OK)
  {
    if (OV7725_StartContinuous(Camera_FrameReady) != OV7725_OK)
    {
      cam_status = OV7725_ERR_DCMI;
    }
  }

  aiReady = BehaviorInfer_Init();

  for(;;)
  {/
    if (osMessageQueueGet(frameQueueHandle, &frame, NULL, 30U) == osOK)
    {
#if SHOW_DIAGNOSTICS
      uint32_t diagNow = HAL_GetTick();
      bool diagShowStats = (diagNow % DIAG_CYCLE_MS) < DIAG_STATS_MS;

      if (diagShowStats && !statShowingStats)
      {
        ST7735_FillScreenFast(COLOR_BLACK);   /* once on entry, not every frame */
      }
      statShowingStats = diagShowStats;

      if (!diagShowStats)
      {
#endif
        ST7735_DrawImageFitted(frame,
                               OV7725_GetWidth(), OV7725_GetHeight(),
                               false);

        ST7735_PrintHex32(0, 72, "CLK ", HAL_RCC_GetSysClockFreq(), COLOR_WHITE, COLOR_BLACK, 1);
#if SHOW_DIAGNOSTICS
      }
#endif

      if (!aiReady)
      {
        ST7735_DrawStringBig(0, 30, "AI ERR", COLOR_WHITE, COLOR_BLACK, 1);
      }
      else if (BehaviorInfer_Run(frame, &res))
      {
        uint32_t now = HAL_GetTick();
        uint32_t held;
        bool frameUnsafe;
        uint8_t frameClass;

#if SHOW_DIAGNOSTICS
        if (!statHaveFirstFrame)
        {
          statFirstFrameTick = now;
          statHaveFirstFrame = true;
        }
        if (res.ms < statMinMs) { statMinMs = res.ms; }
        if (res.ms > statMaxMs) { statMaxMs = res.ms; }
        statSumMs += res.ms;
        statCount++;
#endif

        Window_Push(now, res.prob);
        winTop = Window_Mean(winMean);

        frameUnsafe = (winTop != BEHAVIOR_SAFE)
                   && (winMean[BEHAVIOR_SAFE] < UNSAFE_SAFE_PCT);
        frameClass = frameUnsafe ? winTop : (uint8_t)BEHAVIOR_SAFE;

        if (frameClass != runClass)
        {
          runClass = frameClass;
          runStart = now;
        }
        held = now - runStart;

#if SHOW_DIAGNOSTICS
        if (!diagShowStats)
        {
#endif
          ST7735_DrawStringBig(0,  2, BehaviorInfer_Label(winTop),
                               COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 12, "CONF", winMean[winTop],        3, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 22, "SAFE", winMean[BEHAVIOR_SAFE], 3, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 32, "MS  ", res.ms,                 4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_DrawStringBig(0, 42, unsafeState ? "ALARM" : "OK",
                               COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 52, "HOLD", held, 4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 62, "FPS ", s_winCount, 3, COLOR_WHITE, COLOR_BLACK, 1);
#if SHOW_DIAGNOSTICS
        }
        else
        {
          uint32_t statMeanMs   = (statSumMs + (statCount / 2U)) / statCount;
          uint32_t statElapsedS = (diagNow - statFirstFrameTick) / 1000U;

          ST7735_PrintU32(0,  2, "MIN ", statMinMs,    4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 12, "AVG ", statMeanMs,   4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 22, "MAX ", statMaxMs,    4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 32, "CNT ", statCount,    5, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 42, "SEC ", statElapsedS, 5, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 52, "DROP", OV7725_GetDroppedFrames(), 4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_PrintU32(0, 62, "ERR ", OV7725_GetErrorCount(),    4, COLOR_WHITE, COLOR_BLACK, 1);
          ST7735_DrawStringBig(0, 72, unsafeState ? "ALARM" : "OK",
                               COLOR_WHITE, COLOR_BLACK, 1);
        }
#endif

        if (runClass != BEHAVIOR_SAFE)
        {
          if (!unsafeState && (held >= (uint32_t)g_dwellMs[runClass]))
          {
            unsafeState = true;
            alertId = ALERT_MSG_UNSAFE;
            osMessageQueuePut(CommunicationQueueHandle, &alertId, 0, 0);
          }
        }
        else if (unsafeState && (held >= SAFE_CLEAR_MS))
        {
          unsafeState = false;
          alertId = ALERT_MSG_SAFE;
          osMessageQueuePut(CommunicationQueueHandle, &alertId, 0, 0);
        }
      }

      OV7725_ReleaseFrame(frame);
    }

    /* Manual LED test: forces the alarm path without waiting for the model. */
    if (Button_RisingEdge_PC13()) {
      alertId = ALERT_MSG_UNSAFE;
      osMessageQueuePut(CommunicationQueueHandle, &alertId, 0, 0);
    }
  }
  /* USER CODE END StartImageProcessing */
}

/* USER CODE BEGIN Header_StartReactionTask */
/**
* @brief Function implementing the reactionTask thread.
* @param argument: Not used
* @retval None
*/
/* USER CODE END Header_StartReactionTask */
void StartReactionTask(void *argument)
{
  /* USER CODE BEGIN StartReactionTask */
  /* Infinite loop */
  uint8_t receivedAlertId;
  bool unsafe = false;
  uint8_t beat = 0U;
for (;;)
{
    if (osMessageQueueGet(CommunicationQueueHandle, &receivedAlertId, NULL, 100U) == osOK)
    {
        if (receivedAlertId == ALERT_MSG_UNSAFE)    { unsafe = true;  }
        else if (receivedAlertId == ALERT_MSG_SAFE) { unsafe = false; }
    }

    if (unsafe)
    {
        HAL_GPIO_WritePin(GPIOE, GPIO_PIN_3, GPIO_PIN_SET);
        HAL_GPIO_WritePin(GPIOD, GPIO_PIN_2, GPIO_PIN_RESET);
    }
    else
    {
        if (++beat >= 5U) { beat = 0U; HAL_GPIO_TogglePin(GPIOE, GPIO_PIN_3); }
        HAL_GPIO_WritePin(GPIOD, GPIO_PIN_1, GPIO_PIN_SET);
        HAL_GPIO_WritePin(GPIOD, GPIO_PIN_2, GPIO_PIN_RESET);
    }
}
  /* USER CODE END StartReactionTask */
}

 /* MPU Configuration */

void MPU_Config(void)
{
  MPU_Region_InitTypeDef MPU_InitStruct = {0};

  /* Disables the MPU */
  HAL_MPU_Disable();

  /** Initializes and configures the Region and the memory to be protected
  */
  MPU_InitStruct.Enable = MPU_REGION_ENABLE;
  MPU_InitStruct.Number = MPU_REGION_NUMBER0;
  MPU_InitStruct.BaseAddress = 0x0;
  MPU_InitStruct.Size = MPU_REGION_SIZE_4GB;
  MPU_InitStruct.SubRegionDisable = 0x87;
  MPU_InitStruct.TypeExtField = MPU_TEX_LEVEL0;
  MPU_InitStruct.AccessPermission = MPU_REGION_NO_ACCESS;
  MPU_InitStruct.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  MPU_InitStruct.IsShareable = MPU_ACCESS_SHAREABLE;
  MPU_InitStruct.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
  MPU_InitStruct.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

  HAL_MPU_ConfigRegion(&MPU_InitStruct);
  /* Enables the MPU */
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);

}

/**
  * @brief  Period elapsed callback in non blocking mode
  * @note   This function is called  when TIM6 interrupt took place, inside
  * HAL_TIM_IRQHandler(). It makes a direct call to HAL_IncTick() to increment
  * a global variable "uwTick" used as application time base.
  * @param  htim : TIM handle
  * @retval None
  */
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
  /* USER CODE BEGIN Callback 0 */

  /* USER CODE END Callback 0 */
  if (htim->Instance == TIM6)
  {
    HAL_IncTick();
  }
  /* USER CODE BEGIN Callback 1 */

  /* USER CODE END Callback 1 */
}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* Direct register writes, no HAL: this can fire from SystemClock_Config,
     before HAL_Init and before MX_GPIO_Init, so nothing else is set up yet.
     A fast blink here is distinguishable from reactionTask's 500 ms heartbeat
     and from the solid-on alarm - without it a hang in here is indistinguishable
     from a board that never booted (CLAUDE.md section 8). */
  RCC->AHB4ENR |= RCC_AHB4ENR_GPIOEEN;
  GPIOE->MODER = (GPIOE->MODER & ~(3U << 6)) | (1U << 6);
  __disable_irq();
  while (1)
  {
    GPIOE->ODR ^= (1U << 3);
    for (volatile uint32_t i = 0; i < 200000; i++) { }
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
