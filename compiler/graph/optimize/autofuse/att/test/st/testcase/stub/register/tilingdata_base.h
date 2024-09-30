#ifndef ATT_TILING_DATA_STUB_H_
#define ATT_TILING_DATA_STUB_H_

#define BEGIN_TILING_DATA_DEF(struct_name)         \
struct struct_name {

#define TILING_DATA_FIELD_DEF(type, field_name)    \
 public:                                           \
  void set_##field_name(type field_name) {         \
    this->field_name##_ = field_name;              \
  }                                                \
  type get_##field_name() const {                  \
    return this->field_name##_;                    \
  }                                                \
  type field_name##_ = 0;

#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, field_name)  \
  void set_##field_name(struct_type field_name) {         \
    this->field_name##_ = field_name;              \
  }                                                \
  struct_type get_##field_name() const {                  \
    return this->field_name##_;                    \
  }                                                \
  struct_type field_name##_;

#define END_TILING_DATA_DEF };

#define END_TILING_DATA_DEF };
#endif             