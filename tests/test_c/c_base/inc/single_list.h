/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef SINGLE_LIST_
#define SINGLE_LIST_
#include "base.h"
typedef struct tagCSingleListNode {
  struct tagCSingleListNode *next;
} CSingleListNode;

typedef struct {
  CSingleListNode *head;
  CSingleListNode *tail;
} CSingleList;


#define CSingleListNext(curNode) ((curNode) != NULL) ? (curNode)->next : NULL

#define CSingleListForEach(list, curNode, nextNode)                     \
  for ((curNode) = (list)->head, (nextNode) = CSingleListNext(curNode); \
    (curNode) != NULL;                                                  \
    (curNode) = (nextNode), (nextNode) = CSingleListNext(nextNode))

static inline void InitCSingleList(CSingleList *list) {
  list->head = NULL;
  list->tail = NULL;
}

static inline bool IsSingleListEmpty(CSingleList *list) { return list->head == NULL; }

static inline void InsertCSingleListHead(CSingleList *list, CSingleListNode *insertNode) {
  insertNode->next = list->head;
  list->head = insertNode;
  if (list->tail == NULL) {
    list->tail = insertNode;
  }
}

static inline void InsertCSingleListTail(CSingleList *list, CSingleListNode *insertNode) {
  insertNode->next = NULL;
  if (list->tail == NULL) {
    list->head = insertNode;
  } else {
    list->tail->next = insertNode;
  }
  list->tail = insertNode;
}

static inline void InsertCSingleList(CSingleList *list, CSingleListNode *listNode, CSingleListNode *insertNode) {
  insertNode->next = listNode->next;
  listNode->next = insertNode;
  if (list->tail == listNode) {
    list->tail = insertNode;
  }
}

static inline void RemoveCSingleListNode(CSingleList *list, CSingleListNode *listNode) {
  CSingleListNode *curNode;
  CSingleListNode *nextNode;
  CSingleListNode *preNode = NULL;
  CSingleListForEach(list, curNode, nextNode) {
    if (curNode != listNode) {
      preNode = curNode;
      continue;
    }

    if (preNode == NULL) {
      list->head = nextNode;
      if (list->head == NULL) {
        list->tail = NULL;
      }
    } else {
      preNode->next = curNode->next;
      if (nextNode == NULL) {
        list->tail = preNode;
      }
    }
  }
}

static inline void RemoveCSingleListHead(CSingleList *list) {
  RemoveCSingleListNode(list, list->head);
}

static inline void RemoveCSingleListTail(CSingleList *list) {
  RemoveCSingleListNode(list, list->tail);
}
#endif
