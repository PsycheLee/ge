from setuptools import setup, find_packages

setup(
      name='jit_compile',
      packages=find_packages(),
      version='0.1.0',
      py_modules=['ascendc_compile', 'compile_adapter'],  # 需要打包的 Python 文件列表
      install_requires=[       # 添加了依赖的 package
              'typing'
      ],
)